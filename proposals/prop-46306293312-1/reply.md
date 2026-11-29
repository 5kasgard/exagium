```hypothesis
Family: label-tinymlp (64→8→10 MLP with ReLU). The 64 ordinal pixels benefit from mild non-linearity; 8 hidden units add only 592 extra weights over linear, keeping inference near label-linear speed. We tune epoch count on the last 20% of train.in, then retrain on all data. Success: dev accuracy >0.9613 (label-linear) with ≤5058 Ir/item. Failure: accuracy ≤0.9613 or Ir/item >5058.
```

```python
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types, fit=True, params=None):
    """Z-score ordinal features. Returns encoded matrix and params (mean, std per feature)."""
    n, d = X.shape
    if fit:
        means = np.zeros(d, np.float64)
        stds = np.ones(d, np.float64)
        for j, t in enumerate(types):
            v = X[:, j].astype(np.float64)
            if t == "ordinal":
                mu, sd = v.mean(), v.std()
                means[j], stds[j] = mu, (sd if sd > 0 else 1.0)
            else:
                means[j], stds[j] = 0.0, 1.0
        params = (means, stds)
    else:
        means, stds = params
    Z = np.empty((n, d), np.float32)
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            Z[:, j] = ((v - means[j]) / stds[j]).astype(np.float32)
        else:
            Z[:, j] = v.astype(np.float32)
    return Z, params


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def train_step(z, y, W1, b1, W2, b2, L2):
    """One minibatch forward/backward. Returns gradients."""
    a = z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    g = softmax_grad(logits, y)
    gh = (g @ W2.T) * (a > 0)
    grad_W1 = z.T @ gh + L2 * W1
    grad_b1 = gh.sum(0)
    grad_W2 = h.T @ g + L2 * W2
    grad_b2 = g.sum(0)
    return grad_W1, grad_b1, grad_W2, grad_b2


def adam_update(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= beta1; m += (1 - beta1) * gr
        v *= beta2; v += (1 - beta2) * gr * gr
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def accuracy(z, y, W1, b1, W2, b2):
    a = z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n = X.shape[0]

    # Split: first 80% train, last 20% tune (by file order)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Encode on train split
    Z_train, enc_params = encode_features(X_train, types, fit=True)
    Z_tune, _ = encode_features(X_tune, types, fit=False, params=enc_params)
    k = Z_train.shape[1]  # 64

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_acc, best_epoch = -1.0, 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))

    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(split)
        t = 0
        for s in range(0, split, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_train[idx], y_train[idx]
            grads = train_step(z, yy, W1, b1, W2, b2, L2)
            t += 1
            adam_update(params, grads, state, t, LR)
        # Evaluate on tune
        acc = accuracy(Z_tune, y_tune, W1, b1, W2, b2)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch

    # Re-encode on full data
    Z_full, enc_params_full = encode_features(X, types, fit=True)

    # Re-initialize with same RNG state (continued)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Train on full data for best_epoch epochs
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        t = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            grads = train_step(z, yy, W1, b1, W2, b2, L2)
            t += 1
            adam_update(params, grads, state, t, LR)

    # Build lookup tables T[j, v, h] = (v - mu_j)/sd_j * W1[j, h]
    means, stds = enc_params_full
    T = np.empty((64, 256, H), np.float32)
    for j in range(64):
        for v in range(256):
            T[j, v, :] = ((v - means[j]) / stds[j]) * W1[j, :]

    # Write weights.bin: magic, d, H, C; T (d*256*H floats), b1 (H), W2 (H*C), b2 (C)
    magic = 0x54424C31
    out = struct.pack("<4i", magic, 64, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```