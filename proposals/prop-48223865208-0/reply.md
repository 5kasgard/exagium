```hypothesis
Family: label-mlp2x8 (two hidden layers of 8 ReLU units each).
Why: Optdigits has 64 ordinal pixels; a tiny 2-layer MLP adds expressive feature interactions while keeping parameters (≈650) far below label-mlp16 (≈1184), so inference should be cheaper. The validation split (last 20% of train) will pick the epoch count, then we retrain on all data.
Failure sign: If dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5059, the family does not meet the goal.
```

```python
"""label-mlp2x8: two hidden layers (8,8) ReLU for fixed-byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: per-byte z-score (ordinal). Adam lr=3e-3, L2=1e-4, batch=64.
Early stopping on last 20% of train.in (file order), then retrain on all data."""
import json, math, struct, sys

import numpy as np

H1, H2 = 8, 8
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 200
PATIENCE = 10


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

    # encoding: z-score per pixel (all ordinal)
    mu = X_bytes.mean(axis=0).astype(np.float64)
    sd = X_bytes.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    enc = [((np.arange(256) - mu[j]) / sd[j])[:, None] for j in range(d)]  # list of (256,1)

    # encode all data
    Z = np.concatenate([enc[j][X_bytes[:, j]] for j in range(d)], axis=1).astype(np.float32)  # (n, d)

    # split: last 20% for validation (file order)
    val_size = int(0.2 * n)
    train_size = n - val_size
    Z_tr, Z_val = Z[:train_size], Z[train_size:]
    y_tr, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    def init_params():
        W1 = (rng.uniform(-1, 1, (d, H1)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(H1, np.float32)
        W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
        b2 = np.zeros(H2, np.float32)
        W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
        b3 = np.zeros(C, np.float32)
        return [W1, b1, W2, b2, W3, b3]

    def forward(params, z):
        W1, b1, W2, b2, W3, b3 = params
        a1 = z @ W1 + b1
        h1 = np.maximum(a1, 0)
        a2 = h1 @ W2 + b2
        h2 = np.maximum(a2, 0)
        a3 = h2 @ W3 + b3
        return a1, h1, a2, h2, a3

    def loss_grad(params, z, yy):
        W1, b1, W2, b2, W3, b3 = params
        a1, h1, a2, h2, a3 = forward(params, z)
        # softmax cross-entropy gradient
        S = a3 - a3.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        g3 = (P / len(yy)).astype(np.float32)
        # layer 3
        grad_W3 = h2.T @ g3 + L2 * W3
        grad_b3 = g3.sum(0)
        g2 = (g3 @ W3.T) * (a2 > 0)
        # layer 2
        grad_W2 = h1.T @ g2 + L2 * W2
        grad_b2 = g2.sum(0)
        g1 = (g2 @ W2.T) * (a1 > 0)
        # layer 1
        grad_W1 = z.T @ g1 + L2 * W1
        grad_b1 = g1.sum(0)
        return [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

    def accuracy(params, z, yy):
        _, _, _, _, a3 = forward(params, z)
        pred = a3.argmax(axis=1)
        return (pred == yy).mean()

    # --- training on train split with early stopping ---
    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            z_batch, y_batch = Z_tr[idx], y_tr[idx]
            grads = loss_grad(params, z_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = accuracy(params, Z_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # --- retrain on all data for best_epoch epochs ---
    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_batch, y_batch = Z[idx], y[idx]
            grads = loss_grad(params, z_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W1, b1, W2, b2, W3, b3 = params

    # --- build lookup tables T1[j][v] = enc[j][v] * W1[j] (shape d,256,H1) ---
    T1 = np.empty((d, 256, H1), dtype=np.float32)
    for j in range(d):
        T1[j] = (enc[j] @ W1[j][None, :]).astype(np.float32)  # (256,1) @ (1,H1) -> (256,H1)

    # --- save weights ---
    # magic 0x4D4C5032 ('MLP2'), d, H1, H2, C
    header = struct.pack("<5i", 0x4D4C5032, d, H1, H2, C)
    # T1: d * 256 * H1 floats
    # b1: H1
    # W2: H1 * H2
    # b2: H2
    # W3: H2 * C
    # b3: C
    out = header
    out += T1.astype("<f4").tobytes()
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
/* label-mlp2x8 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index.
 * Weight format (little-endian):
 *   int32 magic=0x4D4C5032, d, H1, H2, C
 *   float32 T1[d][256][H1]
 *   float32 b1[H1]
 *   float32 W2[H1][H2]
 *   float32 b2[H2]
 *   float32 W3[H2][C]
 *   float32 b3[C] */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || H1 < 1 || H2 < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * H1 * sizeof(float)
        + (size_t)H1 * sizeof(float)
        + (size_t)H1 * H2 * sizeof(float)
        + (size_t)H2 * sizeof(float)
        + (size_t)H2 * C * sizeof(float)
        + (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *T1 = p; p += (size_t)d * 256 * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (size_t)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (size_t)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *acc3 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // layer 1: acc1 = b1 + sum_j T1[j][xi[j]]
        memcpy(acc1, b1, H1 * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((size_t)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (acc1[u] < 0.0f) acc1[u] = 0.0f;

        // layer 2: acc2 = b2 + acc1 @ W2
        memcpy(acc2, b2, H2 * sizeof(float));
        for (int u = 0; u < H1; u++) {
            float hu = acc1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (size_t)u * H2;
            for (int v = 0; v < H2; v++) acc2[v] += hu * w[v];
        }
        // ReLU
        for (int v = 0; v < H2; v++) if (acc2[v] < 0.0f) acc2[v] = 0.0f;

        // layer 3: acc3 = b3 + acc2 @ W3
        memcpy(acc3, b3, C * sizeof(float));
        for (int v = 0; v < H2; v++) {
            float hv = acc2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (size_t)v * C;
            for (int c = 0; c < C; c++) acc3[c] += hv * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc3[c] > acc3[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```