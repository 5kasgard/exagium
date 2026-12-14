```hypothesis
Family: Field-wise Factorization Machine (FM) with binary output.
Why: The Adult dataset exhibits strong pairwise feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. A low-rank FM captures all pairwise interactions in O(d·k) inference time (d=14, k=4) using per-field embeddings, adding only ~14k parameters over the linear baseline. Training with Adam on the raw 255-bin features is fast, deterministic, and tunes k/learning-rate on the held-out 20% tuning split.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or inference cost > 1000 Ir/item.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR_GRID = [0.1, 0.05, 0.01]
K_GRID = [2, 4, 8]
L2 = 1e-4
BATCH = 256
TUNE_EPOCHS = 5
FINAL_EPOCHS = 15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def compute_scores(X, W, V, bias, k):
    B, d = X.shape
    scores = np.full(B, bias, dtype=np.float32)
    for j in range(d):
        scores += W[j, X[:, j]]
    if k:
        S = np.zeros((B, k), dtype=np.float32)
        sum_sq = np.zeros((B, k), dtype=np.float32)
        for j in range(d):
            V_j = V[j, X[:, j], :]
            S += V_j
            sum_sq += V_j * V_j
        scores += 0.5 * np.sum(S * S - sum_sq, axis=1)
    return scores


def train_epoch(X, y, idx, W, V, bias, k, lr, l2, batch, rng, state):
    m_W, v_W, m_V, v_V, m_b, v_b, t = state
    n = len(idx)
    for s in range(0, n, batch):
        batch_idx = idx[s:s + batch]
        Xb = X[batch_idx]
        yb = y[batch_idx]
        B = len(batch_idx)

        scores = compute_scores(Xb, W, V, bias, k)
        p = sigmoid(scores)
        dL = (p - yb).astype(np.float32)

        grad_W = np.zeros_like(W)
        for j in range(d):
            np.add.at(grad_W[j], Xb[:, j], dL)
        grad_W += l2 * W

        grad_V = np.zeros_like(V)
        if k:
            S = np.zeros((B, k), dtype=np.float32)
            for j in range(d):
                S += V[j, Xb[:, j], :]
            for j in range(d):
                V_j = V[j, Xb[:, j], :]
                g = dL[:, None] * V_j * (S - V_j)
                for l in range(k):
                    np.add.at(grad_V[j, :, l], Xb[:, j], g[:, l])
            grad_V += l2 * V

        grad_b = np.sum(dL) + l2 * bias

        t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        m_W = b1 * m_W + (1 - b1) * grad_W
        v_W = b2 * v_W + (1 - b2) * grad_W * grad_W
        W -= lr * (m_W / (1 - b1 ** t)) / (np.sqrt(v_W / (1 - b2 ** t)) + eps)

        m_V = b1 * m_V + (1 - b1) * grad_V
        v_V = b2 * v_V + (1 - b2) * grad_V * grad_V
        V -= lr * (m_V / (1 - b1 ** t)) / (np.sqrt(v_V / (1 - b2 ** t)) + eps)

        m_b = b1 * m_b + (1 - b1) * grad_b
        v_b = b2 * v_b + (1 - b2) * grad_b * grad_b
        bias -= lr * (m_b / (1 - b1 ** t)) / (np.sqrt(v_b / (1 - b2 ** t)) + eps)

    return W, V, bias, (m_W, v_W, m_V, v_V, m_b, v_b, t)


def evaluate(X, y, W, V, bias, k):
    scores = compute_scores(X, W, V, bias, k)
    preds = (scores > 0).astype(np.int64)
    return np.mean(preds == y)


def init_weights(d, k, rng):
    W = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    bias = 0.0
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    m_b = 0.0; v_b = 0.0; t = 0
    return W, V, bias, (m_W, v_W, m_V, v_V, m_b, v_b, t)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 14 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)

    split = int(n * 0.8)
    train_idx = np.arange(split)
    tune_idx = np.arange(split, n)

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_k = 4
    best_lr = 0.05

    for k in K_GRID:
        for lr in LR_GRID:
            W, V, bias, state = init_weights(d, k, rng)
            for _ in range(TUNE_EPOCHS):
                order = rng.permutation(train_idx)
                W, V, bias, state = train_epoch(X, y, order, W, V, bias, k, lr, L2, BATCH, rng, state)
            acc = evaluate(X[tune_idx], y[tune_idx], W, V, bias, k)
            if acc > best_acc:
                best_acc, best_k, best_lr = acc, k, lr

    W, V, bias, state = init_weights(d, best_k, rng)
    for _ in range(FINAL_EPOCHS):
        order = rng.permutation(n)
        W, V, bias, state = train_epoch(X, y, order, W, V, bias, best_k, best_lr, L2, BATCH, rng, state)

    magic = 0x464D0001
    out = struct.pack("<4if", magic, d, best_k, 1, bias)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float *fptr = (float *)(hd + 4);
    float bias = fptr[0];
    float *W = fptr + 1;
    float *V = W + (long)d * 256;
    long expected = 20 + 4L * d * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = bias;
        for (int j = 0; j < d; j++) score += W[j * 256 + xi[j]];
        for (int l = 0; l < k; l++) {
            float sum = 0.0f, sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[((long)j * 256 + xi[j]) * k + l];
                sum += v; sum_sq += v * v;
            }
            score += 0.5f * (sum * sum - sum_sq);
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```