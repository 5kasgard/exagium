```hypothesis
We propose a factorization machine (FM) with latent dimension k=4, which models all pairwise feature interactions via low-rank embeddings. The FM trick computes interactions in O(d·k) instead of O(d²), keeping inference fast. On tabular data with mixed categorical/ordinal features, FMs typically beat linear models. If dev accuracy ≤ 0.8524 (label-linear) or CPU cost > 2325 Ir/item (label-mlp16), the hypothesis fails.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Learns per-class bias, linear weights, and k-dim embeddings per feature value.
Trains with Adam on cross-entropy; selects learning rate on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

K = 4
SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
L2 = 1e-4
LR_CANDIDATES = [0.01, 0.03, 0.1]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, params, C, d, k):
    """X: (n, d) uint8. Returns scores (n, C)."""
    n = X.shape[0]
    scores = np.zeros((n, C), np.float32)
    for c in range(C):
        bias = params[f'bias_{c}']
        w = params[f'w_{c}']          # (d, 256)
        v = params[f'v_{c}']          # (d, 256, k)
        lin = bias + np.sum(w[np.arange(d), X.T], axis=0)   # (n,)
        sum_emb = np.zeros((n, k), np.float32)
        sum_emb_sq = np.zeros((n, k), np.float32)
        for j in range(d):
            v_j = v[j, X[:, j]]       # (n, k)
            sum_emb += v_j
            sum_emb_sq += v_j * v_j
        inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
        scores[:, c] = lin + inter
    return scores


def softmax_cross_entropy_grad(scores, y):
    """scores (n, C), y (n,) int. Returns gradient wrt scores (n, C)."""
    n = scores.shape[0]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def train_fm(X, y, C, d, k, lr, epochs, batch, l2, rng, verbose=False):
    n = X.shape[0]
    params = {}
    for c in range(C):
        params[f'bias_{c}'] = 0.0
        params[f'w_{c}'] = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
        params[f'v_{c}'] = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    state = {}
    for key, val in params.items():
        state[key] = (np.zeros_like(val), np.zeros_like(val))
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            scores = fm_forward(xb, params, C, d, k)
            g_scores = softmax_cross_entropy_grad(scores, yb).astype(np.float32)
            # gradients
            grads = {}
            for c in range(C):
                g = g_scores[:, c]   # (batch,)
                grads[f'bias_{c}'] = g.sum()
                w = params[f'w_{c}']
                v = params[f'v_{c}']
                gw = np.zeros_like(w)
                gv = np.zeros_like(v)
                for j in range(d):
                    vals = xb[:, j]
                    gw[j, vals] += g
                    gv[j, vals] += g[:, None] * v[j, vals]
                grads[f'w_{c}'] = gw + l2 * w
                grads[f'v_{c}'] = gv + l2 * v
            t += 1
            for key in params:
                m, v_adam = state[key]
                gr = grads[key]
                m *= 0.9; m += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def eval_acc(X, y, params, C, d, k):
    scores = fm_forward(X, params, C, d, k)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_lr = LR_CANDIDATES[0]
    best_acc = -1.0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, split)))
    for lr in LR_CANDIDATES:
        params = train_fm(X_tr, y_tr, C, d, K, lr, epochs, BATCH, L2, rng)
        acc = eval_acc(X_val, y_val, params, C, d, K)
        if acc > best_acc:
            best_acc, best_lr = acc, lr

    # retrain on full data
    final_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    params = train_fm(X, y, C, d, K, best_lr, final_epochs, BATCH, L2, rng)

    # pack weights: magic, d, K, C, then per class: bias, w (d*256), v (d*256*K)
    out = struct.pack("<4i", 0x464D4C31, d, K, C)  # magic 'FML1'
    for c in range(C):
        out += struct.pack("<f", params[f'bias_{c}'])
        out += params[f'w_{c}'].astype("<f4").tobytes()
        out += params[f'v_{c}'].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax over C scores).
 * Weights format: magic 0x464D4C31, d, K, C (int32 each). Then per class:
 *   float bias, float w[d*256], float v[d*256*K]. All little-endian. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16;
    for (int c = 0; c < C; c++) expected += 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -1e30f; unsigned char best_cls = 0;
        for (int c = 0; c < C; c++) {
            float bias = *p++;
            float score = bias;

            const float *w = p; p += d * 256;
            const float *v = p; p += d * 256 * K;

            // linear term
            for (int j = 0; j < d; j++) score += w[j * 256 + xi[j]];

            // FM interaction via sum_emb^2 - sum_emb_sq
            float sum_emb[64] = {0};
            float sum_emb_sq[64] = {0};
            for (int j = 0; j < d; j++) {
                const float *vj = v + (j * 256 + xi[j]) * K;
                for (int u = 0; u < K; u++) {
                    float val = vj[u];
                    sum_emb[u] += val;
                    sum_emb_sq[u] += val * val;
                }
            }
            float inter = 0.0f;
            for (int u = 0; u < K; u++) inter += sum_emb[u] * sum_emb[u] - sum_emb_sq[u];
            score += 0.5f * inter;

            if (score > best_score) { best_score = score; best_cls = (unsigned char)c; }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```