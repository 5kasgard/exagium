```hypothesis
Family: label-mlptanh — a single-hidden-layer MLP with tanh activation and tuned hidden size (4,8,16) on the last 20% of training data. Tanh suits the smooth pixel-intensity manifolds of optdigits better than ReLU, and the small hidden layer keeps inference fast. If dev accuracy ≤ 0.9613 (label-linear) or CPU cost ≥ label-linear, the hypothesis fails.
```

```python
"""label-mlptanh: single hidden layer with tanh, hidden size tuned on last 20% of train.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x54424C32, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [4, 8, 16]  # tuned on validation split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types, fit=True, params=None):
    """Z-score ordinal features. Returns encoded matrix Z and encoding params (list of (mu,sd) or unique_vals)."""
    n, d = X.shape
    if fit:
        params = []
    encodings = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            if fit:
                mu, sd = v.mean(), v.std() or 1.0
                params.append((mu, sd))
            else:
                mu, sd = params[j]
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # 256 x 1
        else:
            if fit:
                vals = np.unique(X[:, j])
                params.append(vals)
            else:
                vals = params[j]
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        encodings.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(encodings)], axis=1).astype(np.float32)
    return Z, params


def train_model(X_tr, y_tr, X_val, y_val, H, rng):
    n, k = X_tr.shape
    C = 10
    # Xavier init for tanh
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / (k + H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_tr[idx], y_tr[idx]
            # forward
            a1 = z @ W1 + b1
            h = np.tanh(a1)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g2 = (probs / len(yy)).astype(np.float32)
            # backprop
            gh = g2 @ W2.T * (1 - h * h)  # derivative of tanh
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g2 + L2 * W2,
                g2.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    a1_val = X_val @ W1 + b1
    h_val = np.tanh(a1_val)
    logits_val = h_val @ W2 + b2
    pred = logits_val.argmax(axis=1)
    acc = (pred == y_val).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Fit encoding on training split only
    Z_tr, enc_params = encode_features(X_tr, types, fit=True)
    Z_val, _ = encode_features(X_val, types, fit=False, params=enc_params)

    rng = np.random.default_rng(SEED)
    best_H, best_acc = H_CANDIDATES[0], -1.0
    for H in H_CANDIDATES:
        rng_train = np.random.default_rng(SEED + H)  # deterministic per H
        acc, _ = train_model(Z_tr, y_tr, Z_val, y_val, H, rng_train)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # Retrain on full data with best_H
    Z_full, enc_params_full = encode_features(X, types, fit=True)
    rng_final = np.random.default_rng(SEED)
    _, final_params = train_model(Z_full, y, Z_full, y, best_H, rng_final)  # validation not used
    W1, b1, W2, b2 = final_params

    # Build per-byte lookup tables T for first layer
    d = X.shape[1]
    off = 0
    T_list = []
    for j, t in enumerate(types):
        if t == "ordinal":
            mu, sd = enc_params_full[j]
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # 256 x 1
        else:
            vals = enc_params_full[j]
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        T_j = (E @ W1[off:off + E.shape[1]]).astype(np.float32)  # 256 x H
        T_list.append(T_j)
        off += E.shape[1]
    T = np.stack(T_list)  # d x 256 x H

    # Write weights
    magic = 0x54424C32
    W = best_H
    out = struct.pack("<4i", magic, d, best_H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-mlptanh inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output: one byte class.
 * Weights format: magic 0x54424C32, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x54424C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    int W = H;
    long expected = 16L + 4L * ((long)d * 256 * W + W + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * W);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) hidden[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) hidden[w] += t[w];
        }
        for (int w = 0; w < W; w++) hidden[w] = tanhf(hidden[w]);
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = hidden[u];
            for (int c = 0; c < C; c++) scores[c] += hu * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```