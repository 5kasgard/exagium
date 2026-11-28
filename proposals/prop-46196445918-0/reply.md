```hypothesis
Family: label-fm (Factorization Machine on per-feature-value embeddings).
Why: Adult has 14 features (mix of ordinal bins and categorical indices) where pairwise interactions are known to help (e.g., education × occupation). A factorization machine with small embedding size K captures these interactions with O(d·K) parameters and O(d²·K) inference, staying far cheaper than GBDT/MLP while adding expressive power over linear.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the family does not justify its complexity.
```

```python
"""label-fm: Factorization Machine for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  magic=0x464D4C31, d, K, C (int32)
  w0 (float32)
  w[d][256] (float32)
  e[d][256][K] (float32)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 50
SAMPLES = 600000
K_CANDIDATES = [2, 4, 8, 16]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def predict_logits(X, w0, w, e):
    """X: (n, d) uint8, w0: scalar, w: (d,256), e: (d,256,K) -> logits (n,)"""
    n, d = X.shape
    K = e.shape[2]
    logits = np.full(n, w0, dtype=np.float32)
    # linear part
    for j in range(d):
        logits += w[j, X[:, j]]
    # pairwise interactions: sum_{i<j} <e_i, e_j>
    # We compute as 0.5 * ( (sum_i e_i)^2 - sum_i e_i^2 ) per example
    # but with K small we can just loop over pairs.
    for i in range(d):
        ei = e[i, X[:, i]]  # (n, K)
        for j in range(i + 1, d):
            ej = e[j, X[:, j]]
            logits += np.sum(ei * ej, axis=1)
    return logits


def train_fm(X, y, K, rng, epochs, batch, lr, l2):
    n, d = X.shape
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    e = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_e, v_e = np.zeros_like(e), np.zeros_like(e)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xi, yi = X[idx], y[idx]
            # forward
            logits = predict_logits(xi, w0, w, e)
            p = sigmoid(logits)
            grad = (p - yi).astype(np.float32)  # (batch,)
            # gradients
            gw0 = grad.mean()
            gw = np.zeros_like(w)
            ge = np.zeros_like(e)
            # linear grads
            for j in range(d):
                vals = xi[:, j]
                np.add.at(gw[j], vals, grad)
            gw /= batch
            # interaction grads
            for i in range(d):
                ei = e[i, xi[:, i]]  # (batch, K)
                for j in range(i + 1, d):
                    ej = e[j, xi[:, j]]
                    # d logits / d ei = ej * grad[:, None]
                    gi = ej * grad[:, None]
                    gj = ei * grad[:, None]
                    np.add.at(ge[i], xi[:, i], gi)
                    np.add.at(ge[j], xi[:, j], gj)
            ge /= batch
            # L2
            gw += l2 * w
            ge += l2 * e
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # e
            m_e = beta1 * m_e + (1 - beta1) * ge
            v_e = beta2 * v_e + (1 - beta2) * ge * ge
            e -= lr * (m_e / (1 - beta1 ** t)) / (np.sqrt(v_e / (1 - beta2 ** t)) + eps)
    return w0, w, e


def eval_acc(X, y, w0, w, e):
    logits = predict_logits(X, w0, w, e)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    n = len(X)
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    best_K = K_CANDIDATES[0]
    best_acc = -1.0
    for K in K_CANDIDATES:
        # train on 80% with fixed epochs
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
        w0, w, e = train_fm(X_tr, y_tr, K, rng, epochs, BATCH, LR, L2)
        acc = eval_acc(X_va, y_va, w0, w, e)
        if acc > best_acc:
            best_acc = acc
            best_K = K

    # retrain on full data with best_K
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, w, e = train_fm(X, y, best_K, rng, epochs, BATCH, LR, L2)

    # write weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, best_K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output record: 1 byte (class 0/1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    /* layout after header: w0 (float), w[d][256], e[d][256][K] */
    float *ptr = (float *)(hd + 4);
    float w0 = *ptr++;
    float *w = ptr; ptr += (long)d * 256;
    float *e = ptr;
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_i = malloc(sizeof(float) * K);
    float *emb_j = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = w0;
        /* linear part */
        for (int j = 0; j < d; j++) logit += w[(long)j * 256 + xi[j]];
        /* pairwise interactions */
        for (int ii = 0; ii < d; ii++) {
            const float *ei = e + ((long)ii * 256 + xi[ii]) * K;
            for (int jj = ii + 1; jj < d; jj++) {
                const float *ej = e + ((long)jj * 256 + xi[jj]) * K;
                float sum = 0.0f;
                for (int kk = 0; kk < K; kk++) sum += ei[kk] * ej[kk];
                logit += sum;
            }
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```