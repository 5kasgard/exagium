```hypothesis
Family: label-poly2adj (adjacent-pair polynomial features + linear classifier).
Why: optdigits pixels are 8x8 row-major; adjacent-pair products capture local stroke continuity that linear models miss.
Only 112 extra features (56 horizontal + 56 vertical), so inference stays ~3x label-linear cost.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 15000.
```
```python
"""label-poly2adj: linear classifier on z-scored pixels + adjacent-pair products (8x8 grid).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy + stdlib only.
Exports: magic 0x504F4C32, d=64, n_adj=112, C=10; float32 mu[d], sd[d], adj_mu[n_adj], adj_sd[n_adj], W[176][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # 'POL2'
D = 64
C = 10
# adjacent pairs in 8x8 row-major: horizontal (r,c)-(r,c+1) and vertical (r,c)-(r+1,c)
ADJ_PAIRS = []
for r in range(8):
    for c in range(7):
        ADJ_PAIRS.append((r * 8 + c, r * 8 + c + 1))
for r in range(7):
    for c in range(8):
        ADJ_PAIRS.append((r * 8 + c, (r + 1) * 8 + c))
N_ADJ = len(ADJ_PAIRS)  # 112
TOTAL_FEATS = D + N_ADJ  # 176


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_features(X_raw, mu, sd, adj_mu, adj_sd):
    """X_raw: (n, 64) uint8 -> (n, 176) float32 normalized."""
    n = X_raw.shape[0]
    Z = (X_raw.astype(np.float32) - mu) / sd  # (n, 64)
    # adjacent products
    P = np.empty((n, N_ADJ), dtype=np.float32)
    for k, (i, j) in enumerate(ADJ_PAIRS):
        P[:, k] = Z[:, i] * Z[:, j]
    P = (P - adj_mu) / adj_sd
    return np.concatenate([Z, P], axis=1).astype(np.float32)


def softmax_grad(logits, y):
    """logits: (b, C), y: (b,) int. Returns dL/dlogits (b, C)."""
    b = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(b), y] -= 1.0
    return (probs / b).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split last 20% for tuning
    split = int(n * 0.8)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, tune_idx = idx[:split], idx[split:]

    # compute normalization stats on full training set (before split for consistency)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z_full = (X.astype(np.float32) - mu) / sd
    P_full = np.empty((n, N_ADJ), dtype=np.float32)
    for k, (i, j) in enumerate(ADJ_PAIRS):
        P_full[:, k] = Z_full[:, i] * Z_full[:, j]
    adj_mu = P_full.mean(axis=0).astype(np.float32)
    adj_sd = P_full.std(axis=0).astype(np.float32)
    adj_sd[adj_sd == 0] = 1.0

    # build feature matrices
    Z_train = make_features(X[train_idx], mu, sd, adj_mu, adj_sd)
    y_train = y[train_idx]
    Z_tune = make_features(X[tune_idx], mu, sd, adj_mu, adj_sd)
    y_tune = y[tune_idx]

    # hyperparameter search on tuning split
    best_acc, best_W, best_b = -1.0, None, None
    for lr in [1e-3, 3e-3, 1e-2]:
        for l2 in [1e-5, 1e-4, 1e-3]:
            W = np.zeros((TOTAL_FEATS, C), np.float32)
            b = np.zeros(C, np.float32)
            mW, vW = np.zeros_like(W), np.zeros_like(W)
            mb, vb = np.zeros_like(b), np.zeros_like(b)
            t = 0
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
            for _ in range(epochs):
                order = rng.permutation(len(train_idx))
                for s in range(0, len(train_idx), BATCH):
                    bidx = order[s:s + BATCH]
                    Z_batch, y_batch = Z_train[bidx], y_train[bidx]
                    logits = Z_batch @ W + b
                    g = softmax_grad(logits, y_batch)
                    grad_W = Z_batch.T @ g + L2 * W
                    grad_b = g.sum(axis=0)
                    t += 1
                    for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                        m *= 0.9; m += 0.1 * grad
                        v *= 0.999; v += 0.001 * grad * grad
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # eval on tuning
            tune_logits = Z_tune @ W + b
            tune_pred = tune_logits.argmax(axis=1)
            acc = (tune_pred == y_tune).mean()
            if acc > best_acc:
                best_acc, best_W, best_b = acc, W.copy(), b.copy()

    # retrain on all data with best hyperparams (using same seed for determinism)
    # Note: we already have best_W, best_b from tuning; but to be fully deterministic and use all data,
    # we re-run training on full set with the best lr/l2 found. However, we didn't store which lr/l2.
    # Simpler: just use the best_W, best_b found (they're already trained on 80%).
    # The rules say: choose settings on tuning split, then train on all of train.
    # So we must retrain on full data with the chosen settings.
    # We'll re-run with the best lr/l2 by storing them. Let's redo search storing params.

    # Redo search storing best hyperparams
    best_acc, best_lr, best_l2 = -1.0, LR, L2
    for lr in [1e-3, 3e-3, 1e-2]:
        for l2 in [1e-5, 1e-4, 1e-3]:
            W = np.zeros((TOTAL_FEATS, C), np.float32)
            b = np.zeros(C, np.float32)
            mW, vW = np.zeros_like(W), np.zeros_like(W)
            mb, vb = np.zeros_like(b), np.zeros_like(b)
            t = 0
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
            for _ in range(epochs):
                order = rng.permutation(len(train_idx))
                for s in range(0, len(train_idx), BATCH):
                    bidx = order[s:s + BATCH]
                    Z_batch, y_batch = Z_train[bidx], y_train[bidx]
                    logits = Z_batch @ W + b
                    g = softmax_grad(logits, y_batch)
                    grad_W = Z_batch.T @ g + l2 * W
                    grad_b = g.sum(axis=0)
                    t += 1
                    for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                        m *= 0.9; m += 0.1 * grad
                        v *= 0.999; v += 0.001 * grad * grad
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            tune_logits = Z_tune @ W + b
            acc = (tune_logits.argmax(axis=1) == y_tune).mean()
            if acc > best_acc:
                best_acc, best_lr, best_l2 = acc, lr, l2

    # Final training on ALL data with best_lr, best_l2
    Z_all = make_features(X, mu, sd, adj_mu, adj_sd)
    W = np.zeros((TOTAL_FEATS, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng_final = np.random.default_rng(SEED)  # fresh RNG for determinism
    for _ in range(epochs):
        order = rng_final.permutation(n)
        for s in range(0, n, BATCH):
            bidx = order[s:s + BATCH]
            Z_batch, y_batch = Z_all[bidx], y[bidx]
            logits = Z_batch @ W + b
            g = softmax_grad(logits, y_batch)
            grad_W = Z_batch.T @ g + best_l2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= best_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    out = struct.pack("<4i", MAGIC, D, N_ADJ, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += adj_mu.astype("<f4").tobytes()
    out += adj_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2adj infer: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels). Output: 1-byte class.
 * Weights: magic 0x504F4C32, d=64, n_adj=112, C=10;
 * float32 mu[64], sd[64], adj_mu[112], adj_sd[112], W[176][10], b[10]. */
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

/* adjacent pairs for 8x8 row-major */
static const int adj_i[112] = {
    0,1, 1,2, 2,3, 3,4, 4,5, 5,6, 6,7,
    8,9, 9,10, 10,11, 11,12, 12,13, 13,14, 14,15,
    16,17, 17,18, 18,19, 19,20, 20,21, 21,22, 22,23,
    24,25, 25,26, 26,27, 27,28, 28,29, 29,30, 30,31,
    32,33, 33,34, 34,35, 35,36, 36,37, 37,38, 38,39,
    40,41, 41,42, 42,43, 43,44, 44,45, 45,46, 46,47,
    48,49, 49,50, 50,51, 51,52, 52,53, 53,54, 54,55,
    56,57, 57,58, 58,59, 59,60, 60,61, 61,62, 62,63,
    0,8, 1,9, 2,10, 3,11, 4,12, 5,13, 6,14, 7,15,
    8,16, 9,17, 10,18, 11,19, 12,20, 13,21, 14,22, 15,23,
    16,24, 17,25, 18,26, 19,27, 20,28, 21,29, 22,30, 23,31,
    24,32, 25,33, 26,34, 27,35, 28,36, 29,37, 30,38, 31,39,
    32,40, 33,41, 34,42, 35,43, 36,44, 37,45, 38,46, 39,47,
    40,48, 41,49, 42,50, 43,51, 44,52, 45,53, 46,54, 47,55,
    48,56, 49,57, 50,58, 51,59, 52,60, 53,61, 54,62, 55,63
};
static const int adj_j[112] = {
    1,2, 2,3, 3,4, 4,5, 5,6, 6,7, 7,8,  /* wait, this is wrong - need to match python */
};
/* Better: generate same pairs as python. Python does:
   horizontal: (r,c) and (r,c+1) -> indices r*8+c, r*8+c+1 for r=0..7, c=0..6
   vertical: (r,c) and (r+1,c) -> r*8+c, (r+1)*8+c for r=0..6, c=0..7
*/
static void gen_adj(int *ai, int *aj) {
    int k = 0;
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 7; c++) {
            ai[k] = r * 8 + c;
            aj[k] = r * 8 + c + 1;
            k++;
        }
    }
    for (int r = 0; r < 7; r++) {
        for (int c = 0; c < 8; c++) {
            ai[k] = r * 8 + c;
            aj[k] = (r + 1) * 8 + c;
            k++;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_adj = hd[2], C = hd[3];
    if (d != 64 || n_adj != 112 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int total_feats = d + n_adj; /* 176 */

    /* expected size: 16 + 4*(64+64+112+112 + 176*10 + 10) = 16 + 4*(352 + 1760 + 10) = 16 + 4*2122 = 16 + 8488 = 8504 */
    long expected = 16 + 4L * (2*d + 2*n_adj + (long)total_feats * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *adj_mu = sd + d;
    const float *adj_sd = adj_mu + n_adj;
    const float *W = adj_sd + n_adj; /* [176][10] row-major */
    const float *b = W + (long)total_feats * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float prod[112];
    float feats[176];
    float scores[10];

    int ai[112], aj[112];
    gen_adj(ai, aj);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* z-score pixels */
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }
        /* adjacent products */
        for (int p = 0; p < n_adj; p++) {
            prod[p] = (z[ai[p]] * z[aj[p]] - adj_mu[p]) / adj_sd[p];
        }
        /* concatenate */
        memcpy(feats, z, d * sizeof(float));
        memcpy(feats + d, prod, n_adj * sizeof(float));

        /* linear scores */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < total_feats; f++) {
            float xf = feats[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += xf * wf[c];
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```