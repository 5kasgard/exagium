```hypothesis
Family: label-fm (factorization machine). 
Why: Adult is tabular with 14 categorical/ordinal features; FMs capture pairwise interactions efficiently with low-rank embeddings, often outperforming linear models on such data. 
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the family does not meet the goal.
```

```python
"""label-fm: Factorization Machine for tabular label tasks with byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encodes each of the 14 bytes as a categorical feature (0..255). Learns a bias w0,
per-feature-value weights w, and per-feature-value embedding vectors v (size k).
Scores: logit = w0 + sum(w) + 0.5*( (sum(v))^2 - sum(v^2) ).
Tunes embedding size k on the last 20% of train.in (file order), then retrains on all data.
Exports weights.bin: magic 0x464D4C42, int32 d, k, C; float32 w0; then for each feature j (0..d-1)
and each category c (0..255): float32 w, then k float32 v."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-5
BATCH = 256
EPOCHS = 30
CANDIDATE_K = [4, 8, 16, 32]  # tuning grid


def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_fm(X, y, k, rng, epochs=EPOCHS, batch=BATCH, lr=LR, l2=L2):
    n, d = X.shape
    C = 2
    # parameters: w0, w[d,256], v[d,256,k]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]
            yb = y[idx]
            bsz = len(yb)

            # forward
            # w0 + sum_j w[j, xb[:,j]] + 0.5 * sum_u ( (sum_j v[j, xb[:,j], u])^2 - sum_j v[j, xb[:,j], u]^2 )
            sum_w = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # shape (bsz,)
            sum_v = np.zeros((bsz, k), dtype=np.float32)
            sum_v2 = np.zeros((bsz, k), dtype=np.float32)
            for j in range(d):
                vj = v[j, xb[:, j]]  # (bsz, k)
                sum_v += vj
                sum_v2 += vj * vj
            logit = sum_w + 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32)  # (bsz,)

            # gradients
            gw0 = np.mean(grad_logit)
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)
            for j in range(d):
                cats = xb[:, j]
                # weight gradient
                np.add.at(gw[j], cats, grad_logit)
                # embedding gradient
                # dv = grad_logit[:, None] * (sum_v - vj)
                vj = v[j, cats]
                dv = grad_logit[:, None] * (sum_v - vj)
                np.add.at(gv[j], cats, dv)

            # L2 regularization
            gw += l2 * w
            gv += l2 * v

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (gw0 * gw0)
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)

            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * (gv * gv)
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)
            v -= lr * m_v_hat / (np.sqrt(v_v_hat) + eps)

    return w0, w, v


def predict_fm(X, w0, w, v):
    n, d = X.shape
    k = v.shape[2]
    sum_w = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v2 = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        vj = v[j, X[:, j]]
        sum_v += vj
        sum_v2 += vj * vj
    logit = sum_w + 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    p = 1.0 / (1.0 + np.exp(-logit))
    return (p > 0.5).astype(np.int64)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_k = CANDIDATE_K[0]
    best_acc = -1.0

    for k in CANDIDATE_K:
        w0, w, v = train_fm(X_train, y_train, k, rng)
        pred = predict_fm(X_tune, w0, w, v)
        acc = accuracy(y_tune, pred)
        if acc > best_acc:
            best_acc = acc
            best_k = k

    # retrain on full data with best_k
    w0, w, v = train_fm(X, y, best_k, rng)

    # write weights.bin
    # magic, d, k, C
    C = card["classes"]
    out = struct.pack("<4i", 0x464D4C42, d, best_k, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x464D4C42, int32 d, k, C; float32 w0; float32 w[d][256]; float32 v[d][256][k].
 * All little-endian. Validates file size and record lengths. */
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
    if (nw < 16 || hd[0] != 0x464D4C42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + k));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;                     // [d][256]
    const float *v = w + (long)d * 256;         // [d][256][k]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v2 = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float logit = w0;
        memset(sum_v, 0, sizeof(float) * k);
        memset(sum_v2, 0, sizeof(float) * k);

        for (int j = 0; j < d; j++) {
            int cat = xi[j];
            long base = ((long)j * 256 + cat);
            logit += w[base];
            const float *vj = v + base * k;
            for (int u = 0; u < k; u++) {
                float val = vj[u];
                sum_v[u] += val;
                sum_v2[u] += val * val;
            }
        }
        for (int u = 0; u < k; u++) {
            logit += 0.5f * (sum_v[u] * sum_v[u] - sum_v2[u]);
        }
        float p = 1.0f / (1.0f + expf(-logit));
        unsigned char cls = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    free(sum_v);
    free(sum_v2);
    return 0;
}
```