```hypothesis
Factorization Machine (FM) with class-specific embeddings (k=4) captures pairwise feature interactions (e.g., education×occupation) crucial for Adult income prediction, improving over linear models. The low-rank factorization avoids O(d^2) blowup; inference adds only ~k*d=56 multiply-adds per class over linear, targeting ~1500 Ir/item. If dev accuracy ≤ 0.8524 (label-linear) or cost > 3000 Ir/item, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"k": 4, "lr": 0.03, "l2": 1e-4},
    {"k": 4, "lr": 0.1, "l2": 1e-4},
    {"k": 2, "lr": 0.03, "l2": 1e-4},
    {"k": 8, "lr": 0.03, "l2": 1e-4},
]
SEED = 1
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


def init_params(k, rng):
    # b[2], w[2,14,256], e[2,14,256,k]
    b = rng.normal(0, 0.01, 2).astype(np.float32)
    w = rng.normal(0, 0.01, (2, 14, 256)).astype(np.float32)
    e = rng.normal(0, 0.01, (2, 14, 256, k)).astype(np.float32)
    return b, w, e


def train_fm(X, y, k, lr, l2, rng, n_samples=SAMPLES, batch=BATCH, max_epochs=MAX_EPOCHS):
    n, d = X.shape
    C = 2
    b, w, e = init_params(k, rng)
    # Adam state
    mb, mw, me = np.zeros_like(b), np.zeros_like(w), np.zeros_like(e)
    vb, vw, ve = np.zeros_like(b), np.zeros_like(w), np.zeros_like(e)
    t = 0
    epochs = min(max_epochs, math.ceil(n_samples / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]  # (B, 14)
            yb = y[idx]  # (B,)
            B = len(idx)
            # Forward
            scores = np.zeros((B, 2), np.float32)
            S = np.zeros((B, 2, k), np.float32)
            for c in range(2):
                lin = b[c] + np.sum(w[c][np.arange(14), xb.T], axis=0)
                scores[:, c] = lin
                for f in range(k):
                    Sf = np.sum(e[c, np.arange(14), xb.T, f], axis=0)
                    S[:, c, f] = Sf
                    Qf = np.sum(e[c, np.arange(14), xb.T, f] ** 2, axis=0)
                    scores[:, c] += 0.5 * (Sf * Sf - Qf)
            # Softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            ds = probs.copy()
            ds[np.arange(B), yb] -= 1.0
            ds /= B
            # Gradients
            gb = ds.sum(axis=0)
            gw = np.zeros_like(w)
            ge = np.zeros_like(e)
            for c in range(2):
                dc = ds[:, c]
                for j in range(14):
                    np.add.at(gw[c, j], xb[:, j], dc)
            for c in range(2):
                dc = ds[:, c]
                for f in range(k):
                    Sf = S[:, c, f]
                    for j in range(14):
                        vals = xb[:, j]
                        e_vals = e[c, j, vals, f]
                        grad = dc * (Sf - e_vals)
                        np.add.at(ge[c, j, :, f], vals, grad)
            # L2 regularization
            gb += l2 * b
            gw += l2 * w
            ge += l2 * e
            # Adam update
            t += 1
            for param, grad, m, v in [(b, gb, mb, vb), (w, gw, mw, vw), (e, ge, me, ve)]:
                m *= 0.9
                m += 0.1 * grad
                v *= 0.999
                v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return b, w, e


def evaluate_fm(X, y, b, w, e):
    n = X.shape[0]
    scores = np.zeros((n, 2), np.float32)
    k = e.shape[3]
    for c in range(2):
        lin = b[c] + np.sum(w[c][np.arange(14), X.T], axis=0)
        scores[:, c] = lin
        for f in range(k):
            Sf = np.sum(e[c, np.arange(14), X.T, f], axis=0)
            Qf = np.sum(e[c, np.arange(14), X.T, f] ** 2, axis=0)
            scores[:, c] += 0.5 * (Sf * Sf - Qf)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 14
    assert card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 14)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Tuning split: last 20%
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_cfg = None
    for cfg in GRID:
        k = cfg["k"]
        rng_cfg = np.random.default_rng(SEED)
        b, w, e = train_fm(X_train, y_train, k, cfg["lr"], cfg["l2"], rng_cfg)
        acc = evaluate_fm(X_tune, y_tune, b, w, e)
        if acc > best_acc:
            best_acc = acc
            best_params = (b, w, e)
            best_cfg = cfg
    # Retrain on full data with best config
    rng_final = np.random.default_rng(SEED)
    b, w, e = train_fm(X, y, best_cfg["k"], best_cfg["lr"], best_cfg["l2"], rng_final)
    # Write weights.bin
    k = best_cfg["k"]
    out = struct.pack("<4i", 0x464D3243, 14, k, 2)
    out += b.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree-2, class-specific embeddings) for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3243) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k < 1 || k > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *b = (const float *)(hd + 4);
    const float *w = b + C;
    const float *e = w + (long)C * d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score[2] = {b[0], b[1]};
        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                score[c] += w[(long)c * d * 256 + j * 256 + xi[j]];
            }
        }
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < k; f++) {
                float sum = 0.0f, sum_sq = 0.0f;
                for (int j = 0; j < d; j++) {
                    float val = e[((long)c * d * 256 + j * 256 + xi[j]) * k + f];
                    sum += val;
                    sum_sq += val * val;
                }
                score[c] += 0.5f * (sum * sum - sum_sq);
            }
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```