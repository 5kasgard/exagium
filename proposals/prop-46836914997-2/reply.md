```hypothesis
We propose a Factorization Machine family ("label-fm") that models all pairwise feature interactions via low-rank embeddings (k=8). Adult's mixed categorical/ordinal features (e.g., education × occupation) are known to benefit from interaction terms. FM computes interactions in O(d·k) time using the (∑v)²−∑v² trick, keeping inference fast. With ~65k parameters (C=2, d=14, k=8) and Adam training, it should surpass label-linear (0.8524) and approach label-mlp16 (0.8591) at lower CPU cost. If dev accuracy ≤0.8524 or instructions/item ≥2325, the family does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks (binary/multiclass).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Encodes each of the d input bytes as a categorical field (0..255).
Model: logit_c = w0_c + Σ_j w_c[j][x_j] + ½((Σ_j V_c[j][x_j])² - Σ_j V_c[j][x_j]²).sum()
Hyperparameters chosen on last 20% of train.in (file order), then retrained on all data.
Exported binary format: magic(0x464D0001), d, k, C; float32 w0[C], w[C][d][256], V[C][d][256][k] (row-major)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on validation split)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 30
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """logits: (batch, C), y: (batch,) int. Returns gradient dlogits (batch, C)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def fm_forward(X, w0, w, V, C, d, k):
    """X: (n, d) uint8. Returns logits (n, C)."""
    n = X.shape[0]
    logits = np.zeros((n, C), dtype=np.float32)
    for c in range(C):
        logits[:, c] = w0[c]
        for j in range(d):
            logits[:, c] += w[c, j, X[:, j]]
        # pairwise via (sum_v)^2 - sum_v2
        sum_v = np.zeros((n, k), dtype=np.float32)
        sum_v2 = np.zeros((n, k), dtype=np.float32)
        for j in range(d):
            v = V[c, j, X[:, j]]  # (n, k)
            sum_v += v
            sum_v2 += v * v
        interaction = 0.5 * ((sum_v * sum_v - sum_v2).sum(axis=1))
        logits[:, c] += interaction
    return logits

def fm_backward(X, y, dlogits, w0, w, V, C, d, k, L2, lr, m_w0, v_w0, m_w, v_w, m_V, v_V, t):
    """Adam update for one minibatch. Modifies params and moments in-place."""
    n = X.shape[0]
    # gradients
    gw0 = np.zeros(C, np.float32)
    gw = np.zeros((C, d, 256), np.float32)
    gV = np.zeros((C, d, 256, k), np.float32)

    for c in range(C):
        dc = dlogits[:, c]  # (n,)
        gw0[c] = dc.sum()
        for j in range(d):
            idx = X[:, j]
            np.add.at(gw[c, j], idx, dc)
        # V gradients: for each sample, sum_v_c = Σ_j V_c[j][x_j]
        sum_v = np.zeros((n, k), np.float32)
        for j in range(d):
            sum_v += V[c, j, X[:, j]]
        for j in range(d):
            idx = X[:, j]
            vj = V[c, j, idx]  # (n, k)
            # grad_V = dc[:, None] * (sum_v - vj)
            grad = dc[:, None] * (sum_v - vj)
            np.add.at(gV[c, j], idx, grad)

    # L2 regularization
    gw0 += L2 * w0
    gw += L2 * w
    gV += L2 * V

    # Adam update
    t += 1
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    # w0
    m_w0 *= beta1; m_w0 += (1 - beta1) * gw0
    v_w0 *= beta2; v_w0 += (1 - beta2) * gw0 * gw0
    m_hat = m_w0 / (1 - beta1 ** t)
    v_hat = v_w0 / (1 - beta2 ** t)
    w0 -= lr * m_hat / (np.sqrt(v_hat) + eps)
    # w
    m_w *= beta1; m_w += (1 - beta1) * gw
    v_w *= beta2; v_w += (1 - beta2) * gw * gw
    m_hat = m_w / (1 - beta1 ** t)
    v_hat = v_w / (1 - beta2 ** t)
    w -= lr * m_hat / (np.sqrt(v_hat) + eps)
    # V
    m_V *= beta1; m_V += (1 - beta1) * gV
    v_V *= beta2; v_V += (1 - beta2) * gV * gV
    m_hat = m_V / (1 - beta1 ** t)
    v_hat = v_V / (1 - beta2 ** t)
    V -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return t

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # validation split (last 20% in file order)
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    # initialize parameters
    w0 = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    V = rng.normal(0, 0.01, size=(C, d, 256, K)).astype(np.float32)

    # Adam moments
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # shuffle training data
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits = fm_forward(xb, w0, w, V, C, d, K)
            dlogits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
            t = fm_backward(xb, yb, dlogits, w0, w, V, C, d, K, L2, LR,
                            m_w0, v_w0, m_w, v_w, m_V, v_V, t)

        # validation accuracy
        val_logits = fm_forward(X_val, w0, w, V, C, d, K)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = (w0.copy(), w.copy(), V.copy())
        # print(f"epoch {epoch}: val_acc={val_acc:.4f}", file=sys.stderr)

    # retrain on full data for best_epoch epochs
    if best_params is not None:
        w0, w, V = best_params
        # reset moments
        m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
        m_w, v_w = np.zeros_like(w), np.zeros_like(w)
        m_V, v_V = np.zeros_like(V), np.zeros_like(V)
        t = 0
        for epoch in range(best_epoch):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                xb, yb = X[idx], y[idx]
                logits = fm_forward(xb, w0, w, V, C, d, K)
                dlogits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
                t = fm_backward(xb, yb, dlogits, w0, w, V, C, d, K, L2, LR,
                                m_w0, v_w0, m_w, v_w, m_V, v_V, t)

    # write weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D0001, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (argmax).
 * Weights format: magic(0x464D0001), int32 d, k, C; float32 w0[C], w[C][d][256], V[C][d][256][k] (row-major). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // expected weight size: 4*3 + 4*C + 4*C*d*256 + 4*C*d*256*k
    long expected = 12 + 4L*C + 4L*C*d*256 + 4L*C*d*256*k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *V = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v2 = malloc(sizeof(float) * k);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = w0[c];

        // linear part
        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            for (int c = 0; c < C; c++) {
                logits[c] += w[((long)c * d + j) * 256 + idx];
            }
        }

        // pairwise interactions via (sum_v)^2 - sum_v2
        for (int c = 0; c < C; c++) {
            memset(sum_v, 0, sizeof(float) * k);
            memset(sum_v2, 0, sizeof(float) * k);
            for (int j = 0; j < d; j++) {
                int idx = xi[j];
                const float *v = V + ((long)c * d + j) * 256 * k + idx * k;
                for (int f = 0; f < k; f++) {
                    float val = v[f];
                    sum_v[f] += val;
                    sum_v2[f] += val * val;
                }
            }
            float interaction = 0.0f;
            for (int f = 0; f < k; f++) {
                interaction += sum_v[f] * sum_v[f] - sum_v2[f];
            }
            logits[c] += 0.5f * interaction;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_v); free(sum_v2); free(logits);
    return 0;
}
```