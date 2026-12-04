```hypothesis
A two-hidden-layer MLP with ReLU activations and per-byte lookup tables for the first layer captures higher-order interactions in the 16-byte context better than n-gram smoothing. The first layer uses the same one-hot encoding as label-linear but projects to a 128-unit hidden layer; a second 64-unit hidden layer adds non-linear capacity before the 65-class output. Training uses Adam with early stopping on the tuning split (last 20% of train) then retrains on all data. If dev accuracy does not exceed 0.5157, the model either overfits the small dataset or lacks sufficient capacity for character-level dependencies.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
H1 = 128
H2 = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # Build per-position one-hot encoders (only on training values)
    enc = []
    for j in range(d):
        vals = np.unique(X_bytes[:, j])
        E = np.zeros((256, len(vals)), dtype=np.float32)
        E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
    # Concatenated one-hot dimension
    k = sum(E.shape[1] for E in enc)
    Z = np.concatenate([enc[j][X_bytes[:, j]] for j in range(d)], axis=1).astype(np.float32)

    # Split: last 20% for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]
    Z_train, y_train = Z[train_idx], y[train_idx]
    Z_tune, y_tune = Z[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    def init_params():
        W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H1, np.float32)
        W12 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
        b12 = np.zeros(H2, np.float32)
        W2 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        return [W1, b1, W12, b12, W2, b2]

    def forward(Z, params):
        W1, b1, W12, b12, W2, b2 = params
        a1 = Z @ W1 + b1
        h1 = np.maximum(a1, 0)
        a2 = h1 @ W12 + b12
        h2 = np.maximum(a2, 0)
        logits = h2 @ W2 + b2
        return a1, h1, a2, h2, logits

    def loss_and_grad(Z, y, params):
        W1, b1, W12, b12, W2, b2 = params
        m = Z.shape[0]
        a1, h1, a2, h2, logits = forward(Z, params)
        # Softmax cross-entropy gradient
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(m), y] -= 1.0
        probs /= m
        # Output layer grads
        grad_W2 = h2.T @ probs + L2 * W2
        grad_b2 = probs.sum(axis=0)
        # Backprop to h2
        grad_h2 = probs @ W2.T
        grad_h2 = grad_h2 * (a2 > 0)
        # Second hidden layer grads
        grad_W12 = h1.T @ grad_h2 + L2 * W12
        grad_b12 = grad_h2.sum(axis=0)
        # Backprop to h1
        grad_h1 = grad_h2 @ W12.T
        grad_h1 = grad_h1 * (a1 > 0)
        # First layer grads
        grad_W1 = Z.T @ grad_h1 + L2 * W1
        grad_b1 = grad_h1.sum(axis=0)
        return [grad_W1, grad_b1, grad_W12, grad_b12, grad_W2, grad_b2]

    def accuracy(Z, y, params):
        _, _, _, _, logits = forward(Z, params)
        pred = logits.argmax(axis=1)
        return (pred == y).mean()

    # Training on train split with validation on tune split
    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_acc = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(Z_train))
        for s in range(0, len(Z_train), BATCH):
            idx_batch = order[s:s+BATCH]
            Z_batch, y_batch = Z_train[idx_batch], y_train[idx_batch]
            grads = loss_and_grad(Z_batch, y_batch, params)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Evaluate on tuning set
        acc = accuracy(Z_tune, y_tune, params)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]
        # Early stop if no improvement for 10 epochs
        if epoch - best_epoch >= 10:
            break

    # Retrain on all data for best_epoch epochs
    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            Z_batch, y_batch = Z[idx_batch], y[idx_batch]
            grads = loss_and_grad(Z_batch, y_batch, params)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W1, b1, W12, b12, W2, b2 = params

    # Build per-byte lookup tables for first layer: T[j][byte][H1]
    T = np.zeros((d, 256, H1), dtype=np.float32)
    for j in range(d):
        E = enc[j]  # (256, k_j)
        # W1 is (k, H1); we need the slice for this position
        off = sum(enc[p].shape[1] for p in range(j))
        k_j = enc[j].shape[1]
        W1_j = W1[off:off+k_j]
        T[j] = E @ W1_j  # (256, H1)

    # Pack weights: magic, d, H1, H2, C
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # T: d * 256 * H1 floats
    T_bytes = T.astype("<f4").tobytes()
    # b1, W12, b12, W2, b2
    b1_bytes = b1.astype("<f4").tobytes()
    W12_bytes = W12.astype("<f4").tobytes()
    b12_bytes = b12.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()

    out = header + T_bytes + b1_bytes + W12_bytes + b12_bytes + W2_bytes + b2_bytes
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W12 = b1 + H1;
    const float *b12 = W12 + (long)H1 * H2;
    const float *W2 = b12 + H2;
    const float *b2 = W2 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // First layer: sum T[j][xi[j]] + b1, then ReLU
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // Second layer: h1 @ W12 + b12, then ReLU
        for (int v = 0; v < H2; v++) h2[v] = b12[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W12 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
        }
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        // Output layer: h2 @ W2 + b2
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```