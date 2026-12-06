```hypothesis
Family: label-tanhmlp (one-hidden-layer MLP with tanh activation, per-byte lookup tables).
Why: optdigits pixels are bounded (0–16); tanh's bounded gradient matches this domain better than ReLU,
and the non-linearity captures pixel interactions that linear models miss. The same highly optimized
table-lookup inference as label-linear keeps CPU cost low (~8k Ir/item).
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 15000.
```
```python
"""label-tanhmlp: one-hidden-layer tanh MLP with per-byte lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameter H (hidden units) chosen on last 20% of train.in (file order), then retrained on all train.
Weight format identical to label-linear (magic 0x54424C31, d, H, C, T[d][256][W], b1[W], W2[H][C], b2[C])."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [16, 32, 64, 128]  # tuned on validation split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) and total dim k."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def build_Z(X, enc):
    """Concatenate encoded features."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def train_mlp(Z, y, C, H, rng):
    """Train one-hidden-layer tanh MLP with Adam. Returns (W1, b1, W2, b2)."""
    n, k = Z.shape
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.tanh(a)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # dL/dlogits
            # backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            dh = g @ W2.T
            da = dh * (1.0 - h * h)  # tanh derivative
            grad_W1 = z.T @ da + L2 * W1
            grad_b1 = da.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def eval_accuracy(Z, y, params):
    """Compute accuracy on given data."""
    W1, b1, W2, b2 = params
    h = np.tanh(Z @ W1 + b1)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def pack_weights(card, enc, params, H, C):
    """Serialize weights in label-linear format."""
    W1, b1, W2, b2 = params
    d = card["input"]["bytes"]
    W = H if H else C
    # Build per-byte lookup tables T[j][byte][w] = sum_{feat in byte j} E[byte, feat] * W1[feat, w]
    T_list = []
    off = 0
    for E in enc:
        dim = E.shape[1]
        T_list.append((E.astype(np.float32) @ W1[off:off + dim]).astype(np.float32))
        off += dim
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += np.stack(T_list).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n = len(X)
    split = int(0.8 * n)  # last 20% for tuning
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Encode features on full training set (for final training) and on train split (for tuning)
    enc_full = encode_features(X, types)
    Z_full = build_Z(X, enc_full)
    enc_tr = encode_features(X_tr, types)
    Z_tr = build_Z(X_tr, enc_tr)
    Z_val = build_Z(X_val, enc_tr)  # use same encoders as train split

    rng = np.random.default_rng(SEED)
    best_H, best_acc = 0, -1.0
    for H in H_CHOICES:
        params = train_mlp(Z_tr, y_tr, C, H, rng)
        acc = eval_accuracy(Z_val, y_val, params)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # Retrain on all data with best H
    rng = np.random.default_rng(SEED)  # reset for determinism
    final_params = train_mlp(Z_full, y, C, best_H, rng)
    weights = pack_weights(card, enc_full, final_params, best_H, C)
    open(sys.argv[4], "wb").write(weights)


if __name__ == "__main__":
    main()
```
```c
/* label-tanhmlp inference: ./infer weights.bin in.rec N
 * Same format as label-linear (magic 0x54424C31, d, H, C, T[d][256][W], b1[W], W2[H][C], b2[C]).
 * Hidden layer uses tanh instead of ReLU. Output: one byte per record (class index 0..9). */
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
                float h = tanhf(acc[u]);  /* tanh activation */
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