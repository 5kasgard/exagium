```hypothesis
Family: label-fm (Factorization Machine with binary logistic loss).
Why: Adult has mixed ordinal/categorical features already quantized to 256 values; a degree-2 FM captures pairwise interactions with O(d*k) parameters (d=14, k=4..8) and is fast at inference. It should beat the linear baseline (0.8524) and approach GBDT (0.8664) at lower CPU cost than GBDT.
Failure signal: dev accuracy ≤ 0.853 or Ir/item ≥ 2000.
```

```python
"""Factorization Machine (degree 2) for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0x464D3132, int32 d, int32 k, int32 C(=2)
  float32 w0
  float32 w[d*256]
  float32 V[d*256*k]  (row-major: feature j, value v, factor f)
Hyperparameters chosen on last 20% of train.in (file order), then retrained on all."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
K_CHOICES = [4, 8]
LR_CHOICES = [0.03, 0.01]
L2_CHOICES = [1e-4, 1e-3]
MAX_EPOCHS = 20
BATCH = 256
SAMPLES_PER_EPOCH = 600000  # max samples per epoch, like label-linear

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, w0, w, V, d, k):
    """X: (n, d) uint8. Returns logits (n,)"""
    n = X.shape[0]
    logits = np.full(n, w0, dtype=np.float32)
    # linear term
    for j in range(d):
        logits += w[j*256 + X[:, j]]
    # interaction term: 0.5 * ( (sum_v)^2 - sum_v^2 )
    sum_emb = np.zeros((n, k), dtype=np.float32)
    sum_emb_sq = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        idx = X[:, j]
        Vj = V[j*256* k : (j+1)*256* k].reshape(256, k)
        emb = Vj[idx]  # (n, k)
        sum_emb += emb
        sum_emb_sq += emb * emb
    interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    logits += interaction
    return logits

def train_fm(X, y, d, k, lr, l2, max_epochs, batch, rng):
    n = X.shape[0]
    # init
    w0 = 0.0
    w = rng.normal(0, 0.01, size=d*256).astype(np.float32)
    V = rng.normal(0, 0.01, size=d*256*k).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    steps_per_epoch = max(1, math.ceil(min(SAMPLES_PER_EPOCH, n) / batch))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, min(n, SAMPLES_PER_EPOCH), batch):
            idx = order[s:s+batch]
            xb = X[idx]
            yb = y[idx]
            # forward
            logits = fm_forward(xb, w0, w, V, d, k)
            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))  # (batch,)
            grad = (p - yb).astype(np.float32)  # (batch,)
            # gradients
            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)
            # linear gradient
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_w, j*256 + vals, grad)
            g_w /= len(grad)
            # interaction gradient
            sum_emb = np.zeros((len(grad), k), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                Vj = V[j*256* k : (j+1)*256* k].reshape(256, k)
                sum_emb += Vj[vals]
            for j in range(d):
                vals = xb[:, j]
                Vj = V[j*256* k : (j+1)*256* k].reshape(256, k)
                # g_V[j,v] += grad_i * (sum_emb_i - Vj[v])
                for f in range(k):
                    tmp = grad * (sum_emb[:, f] - Vj[vals, f])
                    np.add.at(g_V, (j*256 + vals)*k + f, tmp)
            g_V /= len(grad)
            # L2 regularization
            g_w += l2 * w
            g_V += l2 * V
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return w0, w, V

def eval_acc(X, y, w0, w, V, d, k):
    logits = fm_forward(X, w0, w, V, d, k)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_weights = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                w0, w, V = train_fm(X_tr, y_tr, d, k, lr, l2, MAX_EPOCHS, BATCH, rng)
                acc = eval_acc(X_val, y_val, w0, w, V, d, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_weights = (w0, w, V)
    # retrain on all data with best hyperparameters
    k, lr, l2 = best_params
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    w0, w, V = train_fm(X, y, d, k, lr, l2, MAX_EPOCHS, BATCH, rng)
    # write weights
    magic = 0x464D3132  # 'FM12'
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x464D3132, int32 d, int32 k, int32 C(=2)
 *   float32 w0
 *   float32 w[d*256]
 *   float32 V[d*256*k] */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_emb_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = w0;
        for (int f = 0; f < k; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += w[j * 256 + v];
            const float *Vjv = V + (j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float emb = Vjv[f];
                sum_emb[f] += emb;
                sum_emb_sq[f] += emb * emb;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            inter += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        }
        logit += inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```