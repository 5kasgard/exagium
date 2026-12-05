```hypothesis
Family: label-mlp-tuned. A one-hidden-layer ReLU MLP with hidden size tuned from {4,8,16,32} on the last 20% of train.in.
Non-linearity should capture pixel interactions in optdigits, boosting accuracy over linear (0.9613) while keeping inference
cheap due to small hidden sizes. If no hidden size beats linear on the tuning split, the family offers no advantage.
```

```python
"""Table family with tuned hidden size for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, uses stdlib + numpy only.
Encodes ordinal features by z-scoring. Trains a one-hidden-layer ReLU MLP (or linear if H=0)
with Adam (lr=3e-3, L2=1e-4, batch=64). Hidden size H is chosen from {4,8,16,32} on the
last 20% of train.in (file order), then retrained on all data. Exports per-byte lookup tables."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_H = [4, 8, 16, 32]  # hidden sizes to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_enc(X, types):
    """Build per-feature encoding matrices from training data X."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def encode(X, enc):
    """Apply encoding matrices to raw byte features."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def softmax_grad(logits, y):
    """Gradient of cross-entropy with softmax: (P - one_hot) / batch."""
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(len(y)), y] -= 1.0
    return (P / len(y)).astype(np.float32)


def train_step(z, y, params, H, state, t):
    """One Adam step, returns updated params and state."""
    W1, b1 = params[0], params[1]
    if H:
        W2, b2 = params[2], params[3]
        a = z @ W1 + b1
        h = np.maximum(a, 0)
        g = softmax_grad(h @ W2 + b2, y)
        gh = (g @ W2.T) * (a > 0)
        grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
    else:
        g = softmax_grad(z @ W1 + b1, y)
        grads = [z.T @ g + L2 * W1, g.sum(0)]
    t += 1
    new_params, new_state = [], []
    for p, gr, (m, v) in zip(params, grads, state):
        m = 0.9 * m + 0.1 * gr
        v = 0.999 * v + 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p = p - LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state, t


def accuracy(z, y, params, H):
    W1, b1 = params[0], params[1]
    if H:
        W2, b2 = params[2], params[3]
        a = z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        logits = z @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_model(Z, y, H, rng):
    """Train on (Z,y) with given H and RNG, return final params."""
    n, k = Z.shape
    C = int(y.max() + 1)
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            params, state, t = train_step(Z[idx], y[idx], params, H, state, t)
    return params


def build_weights(card, X, y, enc, params, H):
    """Pack weights into the binary format expected by infer.c."""
    C = card["classes"]
    d = X.shape[1]
    W = H if H else C
    # Per-byte lookup tables T[j][v][w] = sum_{f} E_j[v][f] * W1[f][w]
    off, T_list = 0, []
    for E in enc:
        T_list.append((E.astype(np.float32) @ params[0][off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T_list)  # shape (d, 256, W)
    b1 = params[1].astype(np.float32)
    header = struct.pack("<4i", 0x54424C31, d, H, C)
    body = T.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        body += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    return header + body


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    n_val = int(0.2 * n)
    train_idx = slice(0, n - n_val)
    val_idx = slice(n - n_val, n)

    best_H, best_acc = 0, -1.0
    for H in CANDIDATE_H:
        rng = np.random.default_rng(SEED + H)
        # Split
        X_tr, y_tr = X_all[train_idx], y_all[train_idx]
        X_va, y_va = X_all[val_idx], y_all[val_idx]
        # Encoding on training split only
        enc = make_enc(X_tr, card["input"]["types"])
        Z_tr = encode(X_tr, enc)
        Z_va = encode(X_va, enc)
        # Train
        params = train_model(Z_tr, y_tr, H, rng)
        # Evaluate
        acc = accuracy(Z_va, y_va, params, H)
        if acc > best_acc or (acc == best_acc and H < best_H):
            best_acc, best_H = acc, H

    # Retrain on full data with best_H
    rng = np.random.default_rng(SEED + best_H)
    enc_full = make_enc(X_all, card["input"]["types"])
    Z_all = encode(X_all, enc_full)
    params = train_model(Z_all, y_all, best_H, rng)
    weights = build_weights(card, X_all, y_all, enc_full, params, best_H)
    open(sys.argv[4], "wb").write(weights)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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