```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed categorical/ordinal features like Adult. Interactions such as (education, occupation) or (capital-gain, hours-per-week) boost accuracy over linear models. The FM adds only d*256*k parameters (e.g., 14*256*8 ≈ 28k floats) and computes interactions in O(d*k) per item, staying fast. If dev accuracy ≤ 0.8524 (label-linear), the family fails.
```

```python
"""Factorization Machine family for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Chooses embedding dim k on last 20% tuning split,
then trains on all data. Exports: magic 0x464D4C31, d, k, C, w0, W[d][256], V[d][256][k] (float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [4, 8, 16]  # embedding dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X_idx, w0, W, V, k):
    """X_idx: (n, d) uint8. Returns logits (n,)."""
    n, d = X_idx.shape
    # linear part
    lin = w0 + np.sum(W[np.arange(d), X_idx.T], axis=0)  # (n,)
    # interaction part
    inter = np.zeros(n, dtype=np.float32)
    for f in range(k):
        Vf = V[:, :, f]  # (d, 256)
        vals = Vf[np.arange(d), X_idx.T]  # (d, n)
        sum_f = np.sum(vals, axis=0)  # (n,)
        sum_sq_f = np.sum(vals * vals, axis=0)
        inter += 0.5 * (sum_f * sum_f - sum_sq_f)
    return lin + inter


def bce_grad(logits, y):
    """Gradient of binary cross-entropy w.r.t logits."""
    # sigmoid = 1/(1+exp(-logits)); grad = sigmoid - y
    # stable: max(logits,0) - logits*y + log(1+exp(-|logits|))
    # derivative: 1/(1+exp(-logits)) - y
    z = np.clip(logits, -30, 30)
    sig = 1.0 / (1.0 + np.exp(-z))
    return sig - y


def train_fm(X, y, k, epochs, rng):
    n, d = X.shape
    # initialize
    w0 = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, k)) * np.sqrt(2.0 / 256)).astype(np.float32)
    params = [w0, W, V]
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]  # (b, d)
            yb = y[idx]  # (b,)
            # forward
            logits = fm_forward(Xb, w0, W, V, k)
            grad_logits = bce_grad(logits, yb).astype(np.float32)  # (b,)
            # gradients
            # w0
            gw0 = np.mean(grad_logits) + L2 * w0
            # W
            gW = np.zeros_like(W)
            for j in range(d):
                vals = Xb[:, j]
                np.add.at(gW[j], vals, grad_logits)
            gW /= len(yb)
            gW += L2 * W
            # V
            gV = np.zeros_like(V)
            for f in range(k):
                Vf = V[:, :, f]
                vals = Vf[np.arange(d), Xb.T]  # (d, b)
                sum_f = np.sum(vals, axis=0)  # (b,)
                # derivative of 0.5*(sum^2 - sum_sq) w.r.t V[j,v,f] = (sum_f - V[j,v,f]) * indicator
                # We'll accumulate per sample
                for b in range(len(yb)):
                    g = grad_logits[b]
                    for j in range(d):
                        v = Xb[b, j]
                        gV[j, v, f] += g * (sum_f[b] - vals[j, b])
            gV /= len(yb)
            gV += L2 * V
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return w0, W, V


def evaluate(X, y, w0, W, V, k):
    logits = fm_forward(X, w0, W, V, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    best_k, best_acc = None, -1.0
    for k in CANDIDATE_K:
        ep = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, len(X_tr))))
        w0, W, V = train_fm(X_tr, y_tr, k, ep, np.random.default_rng(SEED))
        acc = evaluate(X_val, y_val, w0, W, V, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # final train on all data
    ep = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, W, V = train_fm(X, y, best_k, ep, np.random.default_rng(SEED))

    # write weights.bin
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D4C31, d, best_k, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index (0 or 1).
 * Weights format: magic 0x464D4C31, int32 d, k, C; float32 w0, W[d][256], V[d][256][k]. */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 64 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = p + 1 + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(sizeof(float) * k);
    float *sum_sq_f = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float score = w0;
        for (int f = 0; f < k; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += W[(long)j * 256 + v];
            for (int f = 0; f < k; f++) {
                float val = V[((long)j * 256 + v) * k + f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) {
            score += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```