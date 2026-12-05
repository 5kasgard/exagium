```hypothesis
Family: label-emb (embedding-based MLP for tabular data).
Why: The adult dataset mixes ordinal and high-cardinality categorical features. label-linear uses one-hot encoding which is high-dimensional and sparse; label-mlp16 still uses one-hot. An embedding layer per categorical feature compresses the representation, captures similarity, and reduces parameters. A single ReLU layer on top of summed embeddings + scaled ordinal features should match or beat label-linear (0.8524) with similar or lower inference cost.
Failure signal: If dev accuracy ≤ 0.8524 or inference cost (Ir/item) exceeds label-linear by >20%, the approach does not pay off.
```

```python
"""label-emb: embedding + 1-hidden-layer MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Architecture: per categorical feature: 256 x H embedding table.
             per ordinal feature: z-score normalization then learned H-vector.
             Sum all feature contributions -> ReLU(H) -> linear(C).
Hyperparameter H chosen on last 20% of train.in (file order), then retrained on all train.
Exported weights: magic 0x454D4231, d, H, C, d feature-type bytes (0=ordinal,1=categorical),
                  then for each feature: if ordinal: mean,std,W1[H]; if cat: Emb[256,H];
                  then W2[H,C], b2[C]. All float32 little-endian."""
import json, math, struct, sys

import numpy as np

# Hyperparameters to tune on the tuning split
H_CHOICES = [8, 16, 32]
SEED = 1
LR = 3e-3
L2 = 1e-4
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


def adam_step(params, grads, state, t, lr, l2):
    for i, (p, g) in enumerate(zip(params, grads)):
        g = g + l2 * p
        m, v = state[i]
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def train_eval(X_tr, y_tr, X_va, y_va, types, H, rng):
    d = X_tr.shape[1]
    C = 2
    # Initialize parameters
    means = []
    stds = []
    W1_ord = []  # list of (H,) for ordinal features
    emb_cat = []  # list of (256, H) for categorical features
    param_list = []
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X_tr[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            means.append(mu)
            stds.append(sd)
            w = (rng.uniform(-1, 1, H) * math.sqrt(6.0 / H)).astype(np.float32)
            W1_ord.append(w)
            param_list.append(w)
        else:
            e = (rng.uniform(-1, 1, (256, H)) * math.sqrt(6.0 / (256 + H))).astype(np.float32)
            emb_cat.append(e)
            param_list.append(e)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    param_list.append(W2)
    param_list.append(b2)

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in param_list]
    t = 0
    n_tr = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            m = len(yb)
            # Forward
            hidden = np.zeros((m, H), np.float32)
            ord_idx = 0
            cat_idx = 0
            for j, tp in enumerate(types):
                if tp == "ordinal":
                    x = (xb[:, j].astype(np.float32) - means[j]) / stds[j]
                    hidden += x[:, None] * W1_ord[ord_idx]
                    ord_idx += 1
                else:
                    hidden += emb_cat[cat_idx][xb[:, j]]
                    cat_idx += 1
            hidden_pre = hidden.copy()
            np.maximum(hidden, 0, out=hidden)  # ReLU
            logits = hidden @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            probs /= m
            # Backward
            dW2 = hidden.T @ probs
            db2 = probs.sum(0)
            dhidden = probs @ W2.T
            dhidden_pre = dhidden * (hidden_pre > 0)
            grads = []
            ord_idx = 0
            cat_idx = 0
            for j, tp in enumerate(types):
                if tp == "ordinal":
                    x = (xb[:, j].astype(np.float32) - means[j]) / stds[j]
                    g = (x[:, None] * dhidden_pre).sum(0)
                    grads.append(g)
                    ord_idx += 1
                else:
                    g = np.zeros((256, H), np.float32)
                    np.add.at(g, xb[:, j], dhidden_pre)
                    grads.append(g)
                    cat_idx += 1
            grads.append(dW2)
            grads.append(db2)
            t += 1
            adam_step(param_list, grads, state, t, LR, L2)

    # Evaluate on validation
    hidden = np.zeros((X_va.shape[0], H), np.float32)
    ord_idx = 0
    cat_idx = 0
    for j, tp in enumerate(types):
        if tp == "ordinal":
            x = (X_va[:, j].astype(np.float32) - means[j]) / stds[j]
            hidden += x[:, None] * W1_ord[ord_idx]
            ord_idx += 1
        else:
            hidden += emb_cat[cat_idx][X_va[:, j]]
            cat_idx += 1
    np.maximum(hidden, 0, out=hidden)
    logits = hidden @ W2 + b2
    preds = logits.argmax(1)
    acc = (preds == y_va).mean()
    return acc, (means, stds, W1_ord, emb_cat, W2, b2)


def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_H = H_CHOICES[0]
    best_acc = -1.0
    best_params = None
    for H in H_CHOICES:
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, types, H, rng)
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_params = params
    # Retrain on all data with best_H
    rng = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, X[:1], y[:1], types, best_H, rng)  # dummy eval to get params structure
    # Actually retrain properly
    means, stds, W1_ord, emb_cat, W2, b2 = final_params
    # Re-initialize and train on all
    param_list = []
    for j, tp in enumerate(types):
        if tp == "ordinal":
            param_list.append(W1_ord[j])
        else:
            param_list.append(emb_cat[j])
    param_list.append(W2)
    param_list.append(b2)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in param_list]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            m = len(yb)
            hidden = np.zeros((m, best_H), np.float32)
            ord_idx = 0
            cat_idx = 0
            for j, tp in enumerate(types):
                if tp == "ordinal":
                    x = (xb[:, j].astype(np.float32) - means[j]) / stds[j]
                    hidden += x[:, None] * W1_ord[ord_idx]
                    ord_idx += 1
                else:
                    hidden += emb_cat[cat_idx][xb[:, j]]
                    cat_idx += 1
            hidden_pre = hidden.copy()
            np.maximum(hidden, 0, out=hidden)
            logits = hidden @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            probs /= m
            dW2 = hidden.T @ probs
            db2 = probs.sum(0)
            dhidden = probs @ W2.T
            dhidden_pre = dhidden * (hidden_pre > 0)
            grads = []
            ord_idx = 0
            cat_idx = 0
            for j, tp in enumerate(types):
                if tp == "ordinal":
                    x = (xb[:, j].astype(np.float32) - means[j]) / stds[j]
                    g = (x[:, None] * dhidden_pre).sum(0)
                    grads.append(g)
                    ord_idx += 1
                else:
                    g = np.zeros((256, best_H), np.float32)
                    np.add.at(g, xb[:, j], dhidden_pre)
                    grads.append(g)
                    cat_idx += 1
            grads.append(dW2)
            grads.append(db2)
            t += 1
            adam_step(param_list, grads, state, t, LR, L2)

    # Write weights
    type_bytes = bytes([0 if t == "ordinal" else 1 for t in types])
    header = struct.pack("<4i", 0x454D4231, d, best_H, C) + type_bytes
    out = bytearray(header)
    ord_idx = 0
    cat_idx = 0
    for j, tp in enumerate(types):
        if tp == "ordinal":
            out += struct.pack("<ff", means[j], stds[j])
            out += W1_ord[ord_idx].astype("<f4").tobytes()
            ord_idx += 1
        else:
            out += emb_cat[cat_idx].astype("<f4").tobytes()
            cat_idx += 1
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (fixed). Output: 1 byte class index.
 * Weights format: magic 0x454D4231, int32 d, H, C, d feature-type bytes (0=ordinal,1=categorical),
 * then for each feature in order:
 *   ordinal: float mean, float std, float[H] W1
 *   categorical: float[256*H] embedding
 * then float[H*C] W2, float[C] b2. All little-endian float32. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x454D4231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)(wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24);
    int H = (int)(wb[8] | wb[9] << 8 | wb[10] << 16 | (uint32_t)wb[11] << 24);
    int C = (int)(wb[12] | wb[13] << 8 | wb[14] << 16 | (uint32_t)wb[15] << 24);
    if (d <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    if (nw < 16 + d) { fprintf(stderr, "truncated weights\n"); return 3; }
    unsigned char *types = wb + 16;
    const float *ptr = (const float *)(wb + 16 + d);
    const float *end = (const float *)(wb + nw);

    // Allocate feature parameter pointers
    const float **ord_mean = malloc(d * sizeof(float*));
    const float **ord_std = malloc(d * sizeof(float*));
    const float **ord_W1 = malloc(d * sizeof(float*));
    const float **cat_emb = malloc(d * sizeof(float*));
    for (int j = 0; j < d; j++) {
        if (types[j] == 0) { // ordinal
            if (ptr + 2 + H > end) { fprintf(stderr, "truncated ordinal %d\n", j); return 3; }
            ord_mean[j] = ptr; ptr += 2;
            ord_std[j] = ptr; ptr += 1;
            ord_W1[j] = ptr; ptr += H;
        } else { // categorical
            if (ptr + 256 * H > end) { fprintf(stderr, "truncated categorical %d\n", j); return 3; }
            cat_emb[j] = ptr; ptr += 256 * H;
        }
    }
    if (ptr + H * C + C > end) { fprintf(stderr, "truncated output layer\n"); return 3; }
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr; ptr += C;
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Compute hidden pre-activation
        for (int h = 0; h < H; h++) hidden[h] = 0.0f;
        for (int j = 0; j < d; j++) {
            if (types[j] == 0) {
                float xv = (xi[j] - ord_mean[j][0]) / ord_std[j][0];
                const float *w = ord_W1[j];
                for (int h = 0; h < H; h++) hidden[h] += xv * w[h];
            } else {
                const float *e = cat_emb[j] + xi[j] * H;
                for (int h = 0; h < H; h++) hidden[h] += e[h];
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            for (int c = 0; c < C; c++) logits[c] += hv * W2[h * C + c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```