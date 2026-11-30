```hypothesis
Family: label-embmlp (embedding + one-hidden-layer MLP).
Why: Adult has 9 high-cardinality categorical features; label-linear one-hots them, creating a wide sparse input. Dense per-feature embeddings (dim 4) compress this, and a small ReLU layer (H=32) captures feature interactions. Inference stays fast: 14×4 embeddings + 56→32→2 dense.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 1000.
```

```python
"""label-embmlp: per-feature embeddings + one ReLU layer.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy."""
import json, math, struct, sys

import numpy as np

# hyper-parameter grid searched on the tuning split (last 20% of train.in)
EMB_GRID = [4, 8]
HID_GRID = [16, 32, 64]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_eval(X_tr, y_tr, X_va, y_va, d, E, H, C, rng):
    # embeddings: list of (256, E) per feature
    emb = [(rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
           for _ in range(d)]
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = []
    for p in params:
        if isinstance(p, list):
            state.append([(np.zeros_like(e), np.zeros_like(e)) for e in p])
        else:
            state.append((np.zeros_like(p), np.zeros_like(p)))

    def forward(X):
        # X: (n, d) uint8
        n = X.shape[0]
        x_emb = np.empty((n, d * E), np.float32)
        for j in range(d):
            x_emb[:, j * E:(j + 1) * E] = emb[j][X[:, j]]
        h = np.maximum(x_emb @ W1 + b1, 0)
        logits = h @ W2 + b2
        return logits

    def sg(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return (probs / len(y)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            n = len(xb)
            x_emb = np.empty((n, d * E), np.float32)
            for j in range(d):
                x_emb[:, j * E:(j + 1) * E] = emb[j][xb[:, j]]
            a1 = x_emb @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            g = sg(logits, yb)                     # (n, C)
            gh = g @ W2.T * (a1 > 0)               # (n, H)
            # gradients
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(0)
            gW1 = x_emb.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            # embedding grads
            gemb = [np.zeros((256, E), np.float32) for _ in range(d)]
            for j in range(d):
                np.add.at(gemb[j], xb[:, j], gh[:, j * E:(j + 1) * E])
            grads = [gemb, gW1, gb1, gW2, gb2]
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                if isinstance(p, list):
                    for pe, gre, (m, v) in zip(p, gr, state[i]):
                        m *= 0.9; m += 0.1 * gre
                        v *= 0.999; v += 0.001 * gre * gre
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        pe -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                else:
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # validation accuracy
    logits_va = forward(X_va)
    pred_va = logits_va.argmax(1)
    return accuracy(y_va, pred_va), params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)

    # tuning split = last 20% in file order
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_cfg = -1, None, None
    for E in EMB_GRID:
        for H in HID_GRID:
            # fresh rng for each config to keep deterministic
            cfg_rng = np.random.default_rng(SEED + E * 1000 + H)
            acc, params = train_eval(X_tr, y_tr, X_va, y_va, d, E, H, C, cfg_rng)
            if acc > best_acc:
                best_acc, best_params, best_cfg = acc, params, (E, H)

    # retrain on full data with best config
    E, H = best_cfg
    rng_full = np.random.default_rng(SEED + E * 1000 + H + 12345)
    _, final_params = train_eval(X, y, X[:1], y[:1], d, E, H, C, rng_full)  # dummy val
    emb, W1, b1, W2, b2 = final_params

    # write weights.bin
    # magic 0x454D4244 ("EMBD"), d, E, H, C
    header = struct.pack("<5i", 0x454D4244, d, E, H, C)
    # embeddings: d * 256 * E floats
    emb_bytes = b"".join(e.astype("<f4").tobytes() for e in emb)
    # dense weights
    dense_bytes = (W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
                   W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + emb_bytes + dense_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 14 || C != 2 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long emb_sz = (long)d * 256 * E;
    long dense_sz = (long)d * E * H + H + (long)H * C + C;
    if (nw != 20 + 4L * (emb_sz + dense_sz)) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_sz;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        // hidden layer
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_emb[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```