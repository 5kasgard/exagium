```hypothesis
Family: label-embedding-mlp. Learned embeddings for categorical features and normalized linear projections for ordinal features are summed into a low-dimensional vector, followed by one ReLU hidden layer. This reduces input dimensionality vs. one-hot, captures interactions, and should beat label-linear (0.8524) with similar inference cost. If dev accuracy ≤ 0.855, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid for tuning split
GRID = [(4, 16), (8, 32), (16, 64)]  # (E, H)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, types, E, H, epochs, rng, X_val=None, y_val=None):
    C = 2
    d = X.shape[1]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)

    # Initialize parameters
    # Categorical embeddings: list of (256, E)
    cat_emb = [rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32) for _ in range(n_cat)]
    # Ordinal: mean, std, weights (E)
    ord_mean = np.zeros(n_ord, np.float32)
    ord_std = np.ones(n_ord, np.float32)
    ord_w = rng.uniform(-0.1, 0.1, (n_ord, E)).astype(np.float32)
    # Hidden layer: (E, H), bias (H)
    W1 = rng.uniform(-1, 1, (E, H)).astype(np.float32) * math.sqrt(6.0 / E)
    b1 = np.zeros(H, np.float32)
    # Output layer: (H, C), bias (C)
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)

    params = cat_emb + [ord_w, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    total_steps = epochs * steps_per_epoch
    t = 0

    def forward(X_batch, training=True):
        # X_batch: (m, d) uint8
        m = X_batch.shape[0]
        acc = np.zeros((m, E), np.float32)
        # Categorical
        for i, j in enumerate(cat_idx):
            acc += cat_emb[i][X_batch[:, j]]
        # Ordinal
        for i, j in enumerate(ord_idx):
            val = (X_batch[:, j].astype(np.float32) - ord_mean[i]) / ord_std[i]
            acc += val[:, None] * ord_w[i]
        # Hidden
        h = acc @ W1 + b1
        h = np.maximum(h, 0)
        # Output
        logits = h @ W2 + b2
        return logits, h, acc

    def softmax_cross_entropy(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        m = y_batch.shape[0]
        loss = -np.log(probs[np.arange(m), y_batch] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(m), y_batch] -= 1.0
        grad /= m
        return loss, grad.astype(np.float32)

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, acc = forward(Xb)
            loss, g_out = softmax_cross_entropy(logits, yb)

            # Backprop
            g_W2 = h.T @ g_out + L2 * W2
            g_b2 = g_out.sum(axis=0)
            g_h = g_out @ W2.T
            g_h[h <= 0] = 0
            g_W1 = acc.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            g_acc = g_h @ W1.T

            # Gradients for embeddings and ordinal weights
            g_cat_emb = [np.zeros_like(e) for e in cat_emb]
            g_ord_w = np.zeros_like(ord_w)
            for i, j in enumerate(cat_idx):
                np.add.at(g_cat_emb[i], Xb[:, j], g_acc)
            for i, j in enumerate(ord_idx):
                val = (Xb[:, j].astype(np.float32) - ord_mean[i]) / ord_std[i]
                g_ord_w[i] += (val[:, None] * g_acc).sum(axis=0)
                g_ord_w[i] += L2 * ord_w[i]

            grads = g_cat_emb + [g_ord_w, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation check (optional)
        if X_val is not None:
            logits_val, _, _ = forward(X_val)
            preds = logits_val.argmax(axis=1)
            acc_val = (preds == y_val).mean()
            # print(f"  E={E} H={H} epoch {epoch+1} val_acc={acc_val:.4f}")

    # Return all parameters needed for inference
    return {
        'cat_emb': cat_emb,
        'ord_mean': ord_mean,
        'ord_std': ord_std,
        'ord_w': ord_w,
        'W1': W1, 'b1': b1,
        'W2': W2, 'b2': b2,
        'cat_idx': cat_idx, 'ord_idx': ord_idx,
        'E': E, 'H': H, 'C': C, 'd': d, 'types': types
    }

def pack_weights(model):
    d = model['d']
    E = model['E']
    H = model['H']
    C = model['C']
    types = model['types']
    cat_idx = model['cat_idx']
    ord_idx = model['ord_idx']

    # Header: magic, d, E, H, C, types (d bytes)
    magic = 0x454D4244  # "DBME"
    header = struct.pack("<5I", magic, d, E, H, C)
    type_bytes = bytes([1 if t == "categorical" else 0 for t in types])
    header += type_bytes

    # Categorical embeddings
    cat_data = b""
    for i, j in enumerate(cat_idx):
        cat_data += model['cat_emb'][i].astype("<f4").tobytes()

    # Ordinal: mean, std, weights
    ord_data = b""
    for i, j in enumerate(ord_idx):
        ord_data += struct.pack("<ff", model['ord_mean'][i], model['ord_std'][i])
        ord_data += model['ord_w'][i].astype("<f4").tobytes()

    # Hidden layer
    hid_data = model['W1'].astype("<f4").tobytes() + model['b1'].astype("<f4").tobytes()
    # Output layer
    out_data = model['W2'].astype("<f4").tobytes() + model['b2'].astype("<f4").tobytes()

    return header + cat_data + ord_data + hid_data + out_data

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X_all.shape[0]
    split = int(0.8 * n)
    # Tuning split is last 20% in file order
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)

    best_acc = -1
    best_model = None
    best_EH = None

    for E, H in GRID:
        # Use a different seed for each config to avoid correlation, but deterministic
        config_rng = np.random.default_rng(SEED + E * 100 + H)
        model = train_model(X_train, y_train, types, E, H, epochs=min(20, MAX_EPOCHS), rng=config_rng, X_val=X_tune, y_val=y_tune)
        # Evaluate on tuning split
        logits, _, _ = model['cat_emb'], model['ord_w'], model['W1']  # dummy to avoid unused warning
        # We need a forward function; reuse by creating a temporary model dict
        temp_model = {
            'cat_emb': model['cat_emb'],
            'ord_mean': model['ord_mean'],
            'ord_std': model['ord_std'],
            'ord_w': model['ord_w'],
            'W1': model['W1'], 'b1': model['b1'],
            'W2': model['W2'], 'b2': model['b2'],
            'cat_idx': model['cat_idx'], 'ord_idx': model['ord_idx'],
            'E': E, 'H': H, 'C': 2, 'd': X_all.shape[1], 'types': types
        }
        # Quick forward
        m = X_tune.shape[0]
        acc = np.zeros((m, E), np.float32)
        for i, j in enumerate(temp_model['cat_idx']):
            acc += temp_model['cat_emb'][i][X_tune[:, j]]
        for i, j in enumerate(temp_model['ord_idx']):
            val = (X_tune[:, j].astype(np.float32) - temp_model['ord_mean'][i]) / temp_model['ord_std'][i]
            acc += val[:, None] * temp_model['ord_w'][i]
        h = np.maximum(acc @ temp_model['W1'] + temp_model['b1'], 0)
        logits = h @ temp_model['W2'] + temp_model['b2']
        preds = logits.argmax(axis=1)
        tune_acc = (preds == y_tune).mean()
        if tune_acc > best_acc:
            best_acc = tune_acc
            best_EH = (E, H)
            best_model = model

    # Retrain on full data with best config
    E, H = best_EH
    final_rng = np.random.default_rng(SEED + 999)
    final_model = train_model(X_all, y_all, types, E, H, epochs=MAX_EPOCHS, rng=final_rng)

    # Write weights
    out_bytes = pack_weights(final_model)
    open(sys.argv[4], "wb").write(out_bytes)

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    int E = wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24;
    int H = wb[12] | wb[13]<<8 | wb[14]<<16 | wb[15]<<24;
    int C = wb[16] | wb[17]<<8 | wb[18]<<16 | wb[19]<<24;
    if (d <= 0 || E <= 0 || H <= 0 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }

    const unsigned char *types = wb + 20;
    if (nw < 20 + d) { fprintf(stderr, "truncated types\n"); return 3; }

    const float *p = (const float *)(wb + 20 + d);
    const float *cat_emb[14]; int n_cat = 0;
    float ord_mean[14], ord_std[14], *ord_w[14]; int n_ord = 0;
    for (int j = 0; j < d; j++) {
        if (types[j]) {
            cat_emb[n_cat++] = p;
            p += 256 * E;
        } else {
            ord_mean[n_ord] = p[0];
            ord_std[n_ord] = p[1];
            p += 2;
            ord_w[n_ord++] = (float *)p;
            p += E;
        }
    }
    const float *W1 = p; p += E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p; p += C;

    size_t expected = 20 + d + (size_t)n_cat * 256 * E * 4 + n_ord * (2 + E) * 4 + (E * H + H + H * C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * E);
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(acc, 0, E * sizeof(float));
        int ci = 0, oi = 0;
        for (int j = 0; j < d; j++) {
            if (types[j]) {
                const float *emb = cat_emb[ci] + xi[j] * E;
                for (int e = 0; e < E; e++) acc[e] += emb[e];
                ci++;
            } else {
                float val = (xi[j] - ord_mean[oi]) / ord_std[oi];
                const float *w = ord_w[oi];
                for (int e = 0; e < E; e++) acc[e] += val * w[e];
                oi++;
            }
        }
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += acc[e] * W1[e * H + u];
            h[u] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u * C + c];
            s[c] = sum;
        }
        unsigned char best = (s[1] > s[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```