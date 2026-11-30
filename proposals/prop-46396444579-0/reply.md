```hypothesis
Family: label-embmlp (embedding + MLP). Treat all 14 quantized features as categorical indices (0–255), learn per-feature embeddings (dim E), concatenate, then one ReLU layer (H units) or linear (H=0). Embeddings capture non-linear ordinal effects and categorical interactions better than one-hot linear. Hyperparameters (E∈{4,8}, H∈{0,16,32}) chosen on last 20% of train, then retrained on all data. Expected to beat label-linear (0.8524) via learned interactions at similar inference cost (small E,H). Failure: if best val accuracy ≤0.855 or inference slower than label-linear.
```

```python
import json, math, struct, sys
import numpy as np

GRID = [(4, 0), (4, 16), (4, 32), (8, 16), (8, 32)]
SEED, LR, L2, BATCH = 1, 3e-3, 1e-4, 64
VAL_EPOCHS, FULL_EPOCHS, SAMPLES = 10, 30, 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, E, H, C, rng):
    in_dim = d * E
    emb = rng.uniform(-1, 1, (d, 256, E)).astype(np.float32) * math.sqrt(6.0 / 256)
    if H:
        W1 = rng.uniform(-1, 1, (in_dim, H)).astype(np.float32) * math.sqrt(6.0 / in_dim)
        b1 = np.zeros(H, np.float32)
        W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
        b2 = np.zeros(C, np.float32)
        return [emb, W1, b1, W2, b2]
    else:
        W1 = rng.uniform(-1, 1, (in_dim, C)).astype(np.float32) * math.sqrt(6.0 / in_dim)
        b1 = np.zeros(C, np.float32)
        return [emb, W1, b1]


def forward(params, X, d, E, H):
    emb = params[0]
    embs = [emb[j, X[:, j], :] for j in range(d)]
    x = np.concatenate(embs, axis=1)
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        a = x @ W1 + b1
        h = np.maximum(a, 0)
        return h @ W2 + b2, (x, a, h)
    else:
        W1, b1 = params[1], params[2]
        return x @ W1 + b1, (x,)


def backward(params, cache, grad_out, d, E, H, X, L2):
    emb = params[0]
    if H:
        x, a, h = cache
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        grad_W2 = h.T @ grad_out + L2 * W2
        grad_b2 = grad_out.sum(0)
        grad_h = grad_out @ W2.T
        grad_a = grad_h * (a > 0)
        grad_W1 = x.T @ grad_a + L2 * W1
        grad_b1 = grad_a.sum(0)
        grad_x = grad_a @ W1.T
        grad_emb = np.zeros_like(emb)
        off = 0
        for j in range(d):
            g = grad_x[:, off:off + E]
            np.add.at(grad_emb[j], X[:, j], g)
            off += E
        return [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
    else:
        x = cache[0]
        W1, b1 = params[1], params[2]
        grad_W1 = x.T @ grad_out + L2 * W1
        grad_b1 = grad_out.sum(0)
        grad_x = grad_out @ W1.T
        grad_emb = np.zeros_like(emb)
        off = 0
        for j in range(d):
            g = grad_x[:, off:off + E]
            np.add.at(grad_emb[j], X[:, j], g)
            off += E
        return [grad_emb, grad_W1, grad_b1]


def train_epoch(params, X, y, d, E, H, C, rng, state, t):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        xb, yb = X[idx], y[idx]
        logits, cache = forward(params, xb, d, E, H)
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        grad_out = probs / len(yb)
        grads = backward(params, cache, grad_out, d, E, H, xb, L2)
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t


def accuracy(params, X, y, d, E, H, C):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    for i in range(0, n, BATCH):
        xb = X[i:i + BATCH]
        logits, _ = forward(params, xb, d, E, H)
        preds[i:i + len(xb)] = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = card["input"]["bytes"], card["classes"]
    n = X.shape[0]
    n_val = n // 5
    X_tr, y_tr = X[:n - n_val], y[:n - n_val]
    X_val, y_val = X[n - n_val:], y[n - n_val:]

    best_acc, best_cfg, best_params = -1, None, None
    for E, H in GRID:
        rng = np.random.default_rng(SEED)
        params = init_params(d, E, H, C, rng)
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(VAL_EPOCHS):
            t = train_epoch(params, X_tr, y_tr, d, E, H, C, rng, state, t)
        acc = accuracy(params, X_val, y_val, d, E, H, C)
        print(f"E={E} H={H} val_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, (E, H), [p.copy() for p in params]

    E, H = best_cfg
    print(f"Best E={E} H={H} val_acc={best_acc:.4f}", file=sys.stderr)
    rng = np.random.default_rng(SEED)
    params = init_params(d, E, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(FULL_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        t = train_epoch(params, X, y, d, E, H, C, rng, state, t)

    emb = params[0]
    in_dim = d * E
    out = struct.pack("<5i", 0x4D424D45, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes()
    if H:
        out += params[3].astype("<f4").tobytes()
        out += params[4].astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x4D424D45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int in_dim = d * E;
    int W = H ? H : C;
    long expected = 20L + 4L * ((long)d * 256 * E + (long)in_dim * W + W + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)in_dim * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int u = 0; u < E; u++) acc[j * E + u] += e[u];
        }
        const float *logits = acc;
        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) sc[c] += h * W2[(long)u * C + c];
            }
            logits = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```