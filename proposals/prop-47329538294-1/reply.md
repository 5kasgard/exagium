```hypothesis
Family: label-mlp-deep (two-hidden-layer MLP with positional embeddings). It should capture high-order character interactions better than n-grams by learning distributed representations. With H1=256, H2=128, dropout=0.1, it aims to exceed Kneser-Ney's 0.5157 dev accuracy. If dev accuracy stays below 0.50, the architecture is insufficient for this data size.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameter configurations to try on the tuning split (last 20% of train)
CONFIGS = [
    {"H1": 256, "H2": 128, "dropout": 0.1, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 50},
    {"H1": 128, "H2": 64, "dropout": 0.1, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 50},
    {"H1": 256, "H2": 128, "dropout": 0.0, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 50},
]

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def evaluate(model, X, y, C):
    T, b1, W2, b2, W3, b3 = model['T'], model['b1'], model['W2'], model['b2'], model['W3'], model['b3']
    d, H1 = T.shape[0], b1.shape[0]
    H2 = b2.shape[0]
    n = X.shape[0]
    acc1 = np.zeros((n, H1), dtype=np.float32) + b1
    for j in range(d):
        acc1 += T[j, X[:, j], :]
    np.maximum(acc1, 0, out=acc1)
    acc2 = acc1 @ W2 + b2
    np.maximum(acc2, 0, out=acc2)
    logits = acc2 @ W3 + b3
    preds = np.argmax(logits, axis=1)
    return np.mean(preds == y)

def train_config(config, X_train, y_train, X_tune, y_tune, C, d, rng):
    H1, H2 = config["H1"], config["H2"]
    dropout = config["dropout"]
    lr = config["lr"]
    L2 = config["L2"]
    batch = config["batch"]
    max_epochs = config["epochs"]
    n_train = X_train.shape[0]

    scale1 = math.sqrt(6.0 / (d * 256))
    T = (rng.uniform(-1, 1, (d, 256, H1)) * scale1).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    best_acc = -1
    best_params = None

    for epoch in range(max_epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, batch):
            idx = order[s:s+batch]
            xb = X_train[idx]
            yb = y_train[idx]
            bsize = len(idx)

            acc1 = np.zeros((bsize, H1), np.float32) + b1
            for j in range(d):
                acc1 += T[j, xb[:, j], :]
            np.maximum(acc1, 0, out=acc1)
            if dropout > 0:
                mask1 = (rng.random((bsize, H1)) > dropout).astype(np.float32)
                acc1 *= mask1 / (1 - dropout)
            acc2 = acc1 @ W2 + b2
            np.maximum(acc2, 0, out=acc2)
            if dropout > 0:
                mask2 = (rng.random((bsize, H2)) > dropout).astype(np.float32)
                acc2 *= mask2 / (1 - dropout)
            logits = acc2 @ W3 + b3

            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(bsize), yb] -= 1.0
            grad_out = probs / bsize

            grad_W3 = acc2.T @ grad_out + L2 * W3
            grad_b3 = np.sum(grad_out, axis=0)
            grad_acc2 = grad_out @ W3.T
            grad_acc2[acc2 <= 0] = 0
            if dropout > 0:
                grad_acc2 *= mask2 / (1 - dropout)
            grad_W2 = acc1.T @ grad_acc2 + L2 * W2
            grad_b2 = np.sum(grad_acc2, axis=0)
            grad_acc1 = grad_acc2 @ W2.T
            grad_acc1[acc1 <= 0] = 0
            if dropout > 0:
                grad_acc1 *= mask1 / (1 - dropout)
            grad_b1 = np.sum(grad_acc1, axis=0)
            grad_T = np.zeros_like(T)
            for j in range(d):
                np.add.at(grad_T[j], xb[:, j], grad_acc1)
            grad_T += L2 * T

            grads = [grad_T, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        model = {'T': T, 'b1': b1, 'W2': W2, 'b2': b2, 'W3': W3, 'b3': b3}
        acc = evaluate(model, X_tune, y_tune, C)
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    return best_params, best_acc

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_all = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n_all = X_all.shape[0]

    split = int(0.8 * n_all)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)

    best_overall_acc = -1
    best_overall_params = None
    best_config = None

    for config in CONFIGS:
        config_seed = hash(tuple(sorted(config.items()))) & 0xFFFFFFFF
        config_rng = np.random.default_rng(config_seed)
        params, acc = train_config(config, X_train, y_train, X_tune, y_tune, C, d, config_rng)
        if acc > best_overall_acc:
            best_overall_acc = acc
            best_overall_params = params
            best_config = config

    # Retrain on all data with the best config
    H1, H2 = best_config["H1"], best_config["H2"]
    dropout = best_config["dropout"]
    lr = best_config["lr"]
    L2 = best_config["L2"]
    batch = best_config["batch"]
    max_epochs = best_config["epochs"]
    n_train = X_all.shape[0]

    config_rng = np.random.default_rng(hash(tuple(sorted(best_config.items()))) & 0xFFFFFFFF)
    scale1 = math.sqrt(6.0 / (d * 256))
    T = (config_rng.uniform(-1, 1, (d, 256, H1)) * scale1).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (config_rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (config_rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(max_epochs):
        order = config_rng.permutation(n_train)
        for s in range(0, n_train, batch):
            idx = order[s:s+batch]
            xb = X_all[idx]
            yb = y_all[idx]
            bsize = len(idx)

            acc1 = np.zeros((bsize, H1), np.float32) + b1
            for j in range(d):
                acc1 += T[j, xb[:, j], :]
            np.maximum(acc1, 0, out=acc1)
            if dropout > 0:
                mask1 = (config_rng.random((bsize, H1)) > dropout).astype(np.float32)
                acc1 *= mask1 / (1 - dropout)
            acc2 = acc1 @ W2 + b2
            np.maximum(acc2, 0, out=acc2)
            if dropout > 0:
                mask2 = (config_rng.random((bsize, H2)) > dropout).astype(np.float32)
                acc2 *= mask2 / (1 - dropout)
            logits = acc2 @ W3 + b3

            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(bsize), yb] -= 1.0
            grad_out = probs / bsize

            grad_W3 = acc2.T @ grad_out + L2 * W3
            grad_b3 = np.sum(grad_out, axis=0)
            grad_acc2 = grad_out @ W3.T
            grad_acc2[acc2 <= 0] = 0
            if dropout > 0:
                grad_acc2 *= mask2 / (1 - dropout)
            grad_W2 = acc1.T @ grad_acc2 + L2 * W2
            grad_b2 = np.sum(grad_acc2, axis=0)
            grad_acc1 = grad_acc2 @ W2.T
            grad_acc1[acc1 <= 0] = 0
            if dropout > 0:
                grad_acc1 *= mask1 / (1 - dropout)
            grad_b1 = np.sum(grad_acc1, axis=0)
            grad_T = np.zeros_like(T)
            for j in range(d):
                np.add.at(grad_T[j], xb[:, j], grad_acc1)
            grad_T += L2 * T

            grads = [grad_T, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    T, b1, W2, b2, W3, b3 = params

    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    out_bytes = header
    out_bytes += T.astype("<f4").tobytes()
    out_bytes += b1.astype("<f4").tobytes()
    out_bytes += W2.astype("<f4").tobytes()
    out_bytes += b2.astype("<f4").tobytes()
    out_bytes += W3.astype("<f4").tobytes()
    out_bytes += b3.astype("<f4").tobytes()

    with open(weights_out, "wb") as f:
        f.write(out_bytes)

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
    long nw,