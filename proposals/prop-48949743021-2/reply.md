```hypothesis
Factorization Machines (FM) with class-specific embeddings capture all pairwise feature interactions in O(d·k) time, which suits the 14‑feature Adult data where interactions (e.g., education×occupation) are known to be predictive. We treat each of the 14 bytes as a categorical value (256 bins) and learn a first‑order weight plus a k‑dimensional embedding per class. The latent dimension k is chosen on the tuning split (last 20% of train). If dev accuracy does not exceed label‑linear (0.8524) or inference cost grows beyond ~2× label‑linear, the hypothesis fails.
```
```python
"""Factorization Machine family for tabular label tasks with fixed‑size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 first_order[d][256][C], embed[C][d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_KS = [4, 8, 16]  # tried on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_init(d, k, C, rng):
    # first_order: (d, 256, C)
    W1 = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    # embed: (C, d, 256, k)
    V = rng.normal(0, 0.01, (C, d, 256, k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    return [W1, V, b]


def fm_forward(params, X, C, k, store=False):
    """X: (B, d) uint8. Returns logits (B, C) and optionally intermediates."""
    W1, V, b = params
    B, d = X.shape
    logits = b[None, :] + np.zeros((B, C), np.float32)  # (B, C)
    # first order
    for j in range(d):
        logits += W1[j, X[:, j], :]
    # second order
    S = np.zeros((B, C, k), np.float32)  # sum_v
    S_sq = np.zeros((B, C, k), np.float32)  # sum_v_sq
    V_vals = np.zeros((B, d, C, k), np.float32) if store else None
    for c in range(C):
        for j in range(d):
            v = V[c, j, X[:, j], :]  # (B, k)
            if store:
                V_vals[:, j, c, :] = v
            S[:, c, :] += v
            S_sq[:, c, :] += v * v
    second = 0.5 * np.sum(S * S - S_sq, axis=2)  # (B, C)
    logits += second
    if store:
        return logits, S, V_vals
    return logits, None, None


def fm_backward(params, X, y, logits, S, V_vals, C, k, L2):
    """Compute gradients for params. Returns list matching params order."""
    W1, V, b = params
    B, d = X.shape
    # dL/dlogits = softmax - onehot
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(B), y] -= 1.0
    P /= B  # (B, C)

    # bias grad
    db = P.sum(axis=0).astype(np.float32)  # (C,)

    # first order grad
    dW1 = np.zeros_like(W1)
    for j in range(d):
        for c in range(C):
            np.add.at(dW1[j, :, c], X[:, j], P[:, c])

    # embedding grad
    dV = np.zeros_like(V)
    for c in range(C):
        for j in range(d):
            for f in range(k):
                # dL/dV = sum_i P[i,c] * (S[i,c,f] - V_vals[i,j,c,f])
                diff = S[:, c, f] - V_vals[:, j, c, f]  # (B,)
                grad = P[:, c] * diff  # (B,)
                np.add.at(dV[c, j, :, f], X[:, j], grad)

    # L2 regularization
    dW1 += L2 * W1
    dV += L2 * V
    return [dW1, dV, db]


def train_fm(X, y, d, k, C, rng, n_samples, max_epochs):
    params = fm_init(d, k, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    for _ in range(min(max_epochs, math.ceil(n_samples / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, S, V_vals = fm_forward(params, xb, C, k, store=True)
            grads = fm_backward(params, xb, yb, logits, S, V_vals, C, k, L2)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def accuracy(params, X, y, C, k):
    logits, _, _ = fm_forward(params, X, C, k, store=False)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    rng = np.random.default_rng(SEED)
    best_k, best_acc = None, -1.0
    for k in CANDIDATE_KS:
        # train on train_idx
        params = train_fm(X[train_idx], y[train_idx], d, k, C, rng, SAMPLES, MAX_EPOCHS)
        acc = accuracy(params, X[tune_idx], y[tune_idx], C, k)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # retrain on all data with best_k
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_params = train_fm(X, y, d, best_k, C, rng, SAMPLES, MAX_EPOCHS)

    # serialize
    W1, V, b = final_params
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, best_k, C)
    # first_order: (d, 256, C) -> flatten in order d, 256, C
    first_bytes = W1.astype("<f4").tobytes()
    # embed: (C, d, 256, k) -> flatten C, d, 256, k
    embed_bytes = V.astype("<f4").tobytes()
    bias_bytes = b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + first_bytes + embed_bytes + bias_bytes)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (argmax). */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * C * d * 256 * k
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *first = (const float *)(hd + 4);
    const float *embed = first + (long)d * 256 * C;
    const float *bias = embed + (long)C * d * 256 * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    float *sum_v = malloc(k * sizeof(float));
    float *sum_v_sq = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];

        // first order
        for (int j = 0; j < d; j++) {
            const float *w = first + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        // second order per class
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < k; f++) sum_v[f] = sum_v_sq[f] = 0.0f;
            for (int j = 0; j < d; j++) {
                const float *v = embed + (((long)c * d + j) * 256 + xi[j]) * k;
                for (int f = 0; f < k; f++) {
                    float val = v[f];
                    sum_v[f] += val;
                    sum_v_sq[f] += val * val;
                }
            }
            float second = 0.0f;
            for (int f = 0; f < k; f++) second += 0.5f * (sum_v[f] * sum_v[f] - sum_v_sq[f]);
            logits[c] += second;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```