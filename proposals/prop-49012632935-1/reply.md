```hypothesis
A two-hidden-layer MLP with folded first-layer embeddings (per-position byte tables) and ReLU activations. The first layer is precomputed into a lookup table T[d][256][H1] for fast inference, followed by two dense layers (H1→H2→C). This captures higher-order interactions between context bytes than a single hidden layer or linear model, while remaining inference-efficient. Hyperparameters (H1, H2, epochs, LR) are chosen on the last 20% of train.in. Failure to exceed 0.5157 dev accuracy would indicate the model overfits or that n-gram smoothing is fundamentally better for this small dataset.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed seed for determinism
SEED = 1
# Hyperparameter grid to search on the tuning split (last 20% of train.in)
# Each entry: (H1, H2, LR, EPOCHS, BATCH, L2)
GRID = [
    (128, 64, 3e-3, 30, 64, 1e-4),
    (256, 128, 2e-3, 30, 64, 1e-4),
    (256, 64, 1e-3, 40, 128, 1e-4),
    (512, 128, 1e-3, 30, 128, 1e-4),
]
SAMPLES_PER_EPOCH = 600000  # same as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_inputs(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) and total dim."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def fold_first_layer(enc, W1):
    """Compute T[j][b] = E_j[b] @ W1[offset:offset+dim_j] for each position j."""
    T = []
    off = 0
    for E in enc:
        dim = E.shape[1]
        T.append(E.astype(np.float32) @ W1[off:off + dim].astype(np.float32))
        off += dim
    return np.stack(T, axis=0).astype(np.float32)  # (d, 256, H1)


def train_model(X_tr, y_tr, X_val, y_val, H1, H2, LR, EPOCHS, BATCH, L2, C, d, enc):
    """Train and return (params, val_acc). Params: (W1, b1, W2, b2, W3, b3)."""
    n_tr = X_tr.shape[0]
    k_total = sum(E.shape[1] for E in enc)
    rng = np.random.default_rng(SEED)

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (k_total, H1)) * math.sqrt(6.0 / k_total)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute validation embeddings
    Z_val = np.concatenate([E[X_val[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    best_val_acc = -1.0
    best_params = None
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]

            # Forward
            h1 = z @ W1 + b1
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ W3 + b3

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g3 = (probs / len(yy)).astype(np.float32)

            # Backprop
            g_h2_relu = g3 @ W3.T
            g_h2 = g_h2_relu * (h2 > 0)
            g_h1_relu = g_h2 @ W2.T
            g_h1 = g_h1_relu * (h1 > 0)

            grads = [
                z.T @ g_h1 + L2 * W1,
                g_h1.sum(0),
                h1_relu.T @ g_h2 + L2 * W2,
                g_h2.sum(0),
                h2_relu.T @ g3 + L2 * W3,
                g3.sum(0),
            ]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        h1 = Z_val @ W1 + b1
        h1_relu = np.maximum(h1, 0)
        h2 = h1_relu @ W2 + b2
        h2_relu = np.maximum(h2, 0)
        logits = h2_relu @ W3 + b3
        preds = logits.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    enc = encode_inputs(X_tr, types)
    Z_tr = np.concatenate([E[X_tr[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    best_overall = None
    best_val = -1.0
    best_cfg = None

    for H1, H2, LR, EPOCHS, BATCH, L2 in GRID:
        params, val_acc = train_model(X_tr, y_tr, X_val, y_val, H1, H2, LR, EPOCHS, BATCH, L2, C, d, enc)
        if val_acc > best_val:
            best_val = val_acc
            best_overall = params
            best_cfg = (H1, H2, LR, EPOCHS, BATCH, L2)

    # Retrain on full dataset with best config
    H1, H2, LR, EPOCHS, BATCH, L2 = best_cfg
    enc_full = encode_inputs(X, types)
    Z_full = np.concatenate([E[X[:, j]] for j, E in enumerate(enc_full)], axis=1).astype(np.float32)
    final_params, _ = train_model(X, y, X, y, H1, H2, LR, EPOCHS, BATCH, L2, C, d, enc_full)

    W1, b1, W2, b2, W3, b3 = final_params
    T = fold_first_layer(enc_full, W1)  # (d, 256, H1)

    # Write weights.bin
    # Magic: 0x4D4C5032 ('MLP2' little-endian)
    # Format: int32 magic, d, H1, H2, C
    #         float32 T[d][256][H1]
    #         float32 b1[H1]
    #         float32 W2[H1][H2]
    #         float32 b2[H2]
    #         float32 W3[H2][C]
    #         float32 b3[C]
    magic = 0x4D4C5032
    header = struct.pack("<5i", magic, d, H1, H2, C)
    out = header
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header dims\n"); return 3; }

    // Expected weight size:
    // header: 20 bytes
    // T: d * 256 * H1 * 4
    // b1: H1 * 4
    // W2: H1 * H2 * 4
    // b2: H2 * 4
    // W3: H2 * C * 4
    // b3: C * 4
    long expected = 20
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Layer 1: h1 = sum_j T[j][xi[j]] + b1, then ReLU
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // Layer 2: h2 = h1 @ W2 + b2, then ReLU
        for (int v = 0; v < H2; v++) h2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
        }
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        // Output layer: logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```