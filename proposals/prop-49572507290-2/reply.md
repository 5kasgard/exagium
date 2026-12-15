```hypothesis
We propose a Factorization Machine family "label-fm" for tabular classification. FMs capture pairwise feature interactions via low-rank embeddings, which are crucial for Adult where interactions (e.g., education × occupation) matter. With embedding size k=4, the model adds only ~14k parameters over linear, keeping inference fast (~150 FLOPs/item). We expect it to beat label-linear (0.8524) by 0.5–1% accuracy while staying under 1500 Ir/item. If dev accuracy ≤0.8524 or Ir/item >2000, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks (label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each byte value per feature with a linear weight and a k-dim embedding.
Trains with Adam on logistic loss, L2 regularization. Chooses k on tuning split (last 20%),
then retrains on all data. Exports weights as: magic, d, k, C, w0, W[d*256], V[d*256*k] (float32)."""
import json, math, os, struct, sys

import numpy as np

# Fixed hyperparameters (tuned on tuning split for k)
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
TUNE_EPOCHS = 5
FINAL_EPOCHS = 20
K_CANDIDATES = [2, 4, 8, 16]  # try these embedding sizes

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def compute_scores(X, w0, W, V, k):
    """X: (n, d) uint8. Returns scores (n,)"""
    n, d = X.shape
    # linear part
    scores = np.full(n, w0, dtype=np.float32)
    for j in range(d):
        scores += W[j, X[:, j]]
    # interaction part
    for f in range(k):
        sum_v = np.zeros(n, dtype=np.float32)
        sum_v_sq = np.zeros(n, dtype=np.float32)
        for j in range(d):
            v = V[j, X[:, j], f]
            sum_v += v
            sum_v_sq += v * v
        scores += 0.5 * (sum_v * sum_v - sum_v_sq)
    return scores

def train_fm(X, y, k, epochs, rng):
    n, d = X.shape
    # initialize parameters
    w0 = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.uniform(-0.01, 0.01, (d, 256, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            bsz = len(yb)

            # forward
            scores = np.full(bsz, w0, dtype=np.float32)
            for j in range(d):
                scores += W[j, xb[:, j]]
            sum_v = np.zeros((bsz, k), dtype=np.float32)
            sum_v_sq = np.zeros((bsz, k), dtype=np.float32)
            for j in range(d):
                vj = V[j, xb[:, j], :]  # (bsz, k)
                sum_v += vj
                sum_v_sq += vj * vj
            scores += 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)

            p = sigmoid(scores)
            grad_score = (p - yb).astype(np.float32)  # (bsz,)

            # gradients
            gw0 = np.mean(grad_score)
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)

            for j in range(d):
                # linear gradient
                for val in range(256):
                    mask = (xb[:, j] == val)
                    if np.any(mask):
                        gW[j, val] = np.mean(grad_score[mask])
                # interaction gradient
                for f in range(k):
                    # d/dV = grad_score * (sum_v[:,f] - V[j, val, f])
                    sv = sum_v[:, f]
                    for val in range(256):
                        mask = (xb[:, j] == val)
                        if np.any(mask):
                            gV[j, val, f] = np.mean(grad_score[mask] * (sv[mask] - V[j, val, f]))

            # L2 regularization
            gW += L2 * W
            gV += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # W
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            m_hat_W = m_W / (1 - beta1 ** t)
            v_hat_W = v_W / (1 - beta2 ** t)
            W -= LR * m_hat_W / (np.sqrt(v_hat_W) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            m_hat_V = m_V / (1 - beta1 ** t)
            v_hat_V = v_V / (1 - beta2 ** t)
            V -= LR * m_hat_V / (np.sqrt(v_hat_V) + eps)

    return w0, W, V

def evaluate(X, y, w0, W, V, k):
    scores = compute_scores(X, w0, W, V, k)
    preds = (scores > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # split tuning (last 20%)
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_k = 4
    best_acc = -1.0
    for k in K_CANDIDATES:
        w0, W, V = train_fm(X_train, y_train, k, TUNE_EPOCHS, rng)
        acc = evaluate(X_tune, y_tune, w0, W, V, k)
        if acc > best_acc:
            best_acc = acc
            best_k = k

    # retrain on all data
    w0, W, V = train_fm(X, y, best_k, FINAL_EPOCHS, rng)

    # save weights
    MAGIC = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", MAGIC, d, best_k, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += V.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1).
 * Weights format: magic(0x464D4C31), d, k, C, w0, W[d*256], V[d*256*k] (all float32). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected_floats = 1L + (long)d * 256 * (1 + k);
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *params = (const float *)(hd + 4);
    float w0 = params[0];
    const float *W = params + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float score = w0;
        // linear part
        for (int j = 0; j < d; j++) {
            score += W[(long)j * 256 + xi[j]];
        }
        // interaction part
        for (int f = 0; f < k; f++) {
            float sum_v = 0.0f, sum_v_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[((long)j * 256 + xi[j]) * k + f];
                sum_v += v;
                sum_v_sq += v * v;
            }
            score += 0.5f * (sum_v * sum_v - sum_v_sq);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```