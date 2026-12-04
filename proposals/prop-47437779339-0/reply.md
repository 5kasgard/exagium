```hypothesis
Family: label-fm (Factorization Machine degree-2). Captures pairwise pixel interactions via low-rank latent vectors (O(k*d) params), crucial for stroke-like patterns in 8x8 digits. Beats linear (0.9613) at similar inference cost (~5k Ir/item) by modeling feature crosses without full quadratic blowup. Failure: if dev accuracy ≤ 0.9613 or Ir/item > 6000.
```

```python
"""Factorization Machine (degree-2) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Tunes latent dimension k on last 20% of train.in, then retrains on all data.
Exports: magic 0x464D3231, d, k, C; float32 mean[d], std[d], w[C][d], V[C][d][k] (row-major)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (same schedule as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [2, 4, 8]  # latent dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def fm_scores(X, w, V, b=None):
    """X: (n,d), w: (C,d), V: (C,d,k) -> scores (n,C)"""
    n, d = X.shape
    C, _, k = V.shape
    linear = X @ w.T  # (n,C)
    inter = np.zeros((n, C), dtype=np.float32)
    X2 = X * X
    for c in range(C):
        XV = X @ V[c]           # (n,k)
        X2V2 = X2 @ (V[c] * V[c])  # (n,k)
        inter[:, c] = 0.5 * np.sum(XV * XV - X2V2, axis=1)
    scores = linear + inter
    if b is not None:
        scores += b
    return scores


def train_fm(X, y, C, k, rng, epochs, batch, lr, l2):
    n, d = X.shape
    w = np.zeros((C, d), np.float32)
    V = rng.normal(0, 0.01, (C, d, k)).astype(np.float32)
    # Adam state
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # forward
            S = fm_scores(xb, w, V)  # (b,C)
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            g = (P / len(yb)).astype(np.float32)  # (b,C)
            # gradients
            gw = xb.T @ g + l2 * w  # (d,C) -> (C,d)
            gV = np.zeros_like(V)
            xb2 = xb * xb
            for c in range(C):
                xv = xb @ V[c]          # (b,k)
                for f in range(k):
                    gV[c, :, f] = xb.T @ (g[:, c] * xv[:, f]) - xb2.T @ (g[:, c] * V[c, :, f])
            gV += l2 * V
            # Adam update
            t += 1
            for param, grad, m, v in [(w, gw.T, mw, vw), (V, gV, mV, vV)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return w, V


def evaluate(X, y, w, V):
    S = fm_scores(X, w, V)
    pred = S.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # Split: last 20% for tuning
    n = len(X)
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    best_k, best_acc = K_CANDIDATES[0], -1.0
    for k in K_CANDIDATES:
        rng = np.random.default_rng(100 + k)  # deterministic per candidate
        Xtr, mean, std = normalize(train_X.astype(np.float32))
        Xte = normalize(tune_X.astype(np.float32), mean, std)[0]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_X)))
        w, V = train_fm(Xtr, train_y, C, k, rng, epochs, BATCH, LR, L2)
        acc = evaluate(Xte, tune_y, w, V)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on all data with best_k
    rng = np.random.default_rng(SEED)
    X_all, mean, std = normalize(X.astype(np.float32))
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w, V = train_fm(X_all, y, C, best_k, rng, epochs, BATCH, LR, L2)

    # Pack weights: magic, d, k, C; mean[d], std[d], w[C][d], V[C][d][k]
    magic = 0x464D3231  # 'FM21'
    header = struct.pack("<4i", magic, d, best_k, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            w.astype("<f4").tobytes() +
            V.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree-2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format: magic 0x464D3231, int32 d, k, C; float32 mean[d], std[d], w[C][d], V[C][d][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d <= 0 || k <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)C * d + (long)C * d * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *w    = std + d;
    const float *V    = w + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        /* compute scores */
        for (int c = 0; c < C; c++) {
            const float *wc = w + (long)c * d;
            const float *Vc = V + (long)c * d * k;
            float linear = 0.0f;
            for (int j = 0; j < d; j++) linear += wc[j] * xn[j];

            float inter = 0.0f;
            for (int f = 0; f < k; f++) {
                float sum_vx = 0.0f, sum_vx2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = Vc[(long)j * k + f] * xn[j];
                    sum_vx += v;
                    sum_vx2 += v * v;
                }
                inter += 0.5f * (sum_vx * sum_vx - sum_vx2);
            }
            scores[c] = linear + inter;
        }

        /* argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```