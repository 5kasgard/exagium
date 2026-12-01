```hypothesis
Factorization Machines (FM) capture pairwise feature interactions efficiently via low-rank embeddings, which suits tabular data with mixed ordinal/categorical columns. The Adult dataset has 14 features (6 ordinal, 8 categorical) where interactions (e.g., education×occupation) are known to be predictive. A 2nd-order FM with embedding size D=8 adds only ~18k parameters (vs linear's ~3.6k) and computes interactions in O(d·D) using the sum‑of‑embeddings trick, keeping inference fast. If dev accuracy does not exceed label-linear's 0.8524 by at least 0.005, the extra complexity is not justified.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each byte value (0-255) per feature with a linear weight and a D-dim embedding.
Trains with Adam (lr=3e-3, L2=1e-4, batch=64) for min(100, ceil(600000/n)) epochs.
Chooses embedding size D on the last 20% tuning split (D in {2,4,8,16}), then retrains on all data.
Weights format: magic=0x464D3231, int32 d, D, C; float32 bias, linear[d*256], emb[d*256*D]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
D_CANDIDATES = [2, 4, 8, 16]
TUNE_EPOCHS = 10  # epochs for tuning search


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_init(d, D, C, rng):
    # C is 2 but we use binary logit; keep C for format compatibility
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), np.float32)
    emb = (rng.uniform(-0.01, 0.01, (d, 256, D)) * math.sqrt(6.0 / (256 * D))).astype(np.float32)
    return bias, linear, emb


def fm_forward(X, bias, linear, emb):
    """X: (n, d) uint8. Returns logits (n,)"""
    n, d = X.shape
    D = emb.shape[2]
    # linear part
    logits = np.full(n, bias, np.float32)
    for i in range(d):
        logits += linear[i, X[:, i]]
    # interaction part via sum-embedding trick
    sum_v = np.zeros((n, D), np.float32)
    sum_v2 = np.zeros((n, D), np.float32)
    for i in range(d):
        v = emb[i, X[:, i]]          # (n, D)
        sum_v += v
        sum_v2 += v * v
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    logits += inter
    return logits


def fm_backward(X, y, logits, bias, linear, emb, L2):
    n, d = X.shape
    D = emb.shape[2]
    p = 1.0 / (1.0 + np.exp(-logits))
    grad_score = (p - y).astype(np.float32)  # (n,)
    # bias gradient
    db = np.mean(grad_score)
    # linear gradients
    dlinear = np.zeros_like(linear)
    for i in range(d):
        np.add.at(dlinear[i], X[:, i], grad_score)
    dlinear /= n
    dlinear += L2 * linear
    # embedding gradients
    demb = np.zeros_like(emb)
    sum_v = np.zeros((n, D), np.float32)
    for i in range(d):
        sum_v += emb[i, X[:, i]]
    for i in range(d):
        v = emb[i, X[:, i]]          # (n, D)
        g = grad_score[:, None] * (sum_v - v)  # (n, D)
        np.add.at(demb[i], X[:, i], g)
    demb /= n
    demb += L2 * emb
    return db, dlinear, demb


def train_fm(X, y, d, D, epochs, rng):
    C = 2
    bias, linear, emb = fm_init(d, D, C, rng)
    n = X.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    total_steps = epochs * steps_per_epoch
    # Adam state
    m_b, v_b = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = fm_forward(xb, bias, linear, emb)
            db, dlin, demb = fm_backward(xb, yb, logits, bias, linear, emb, L2)
            t += 1
            # Adam updates
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # bias
            m_b = beta1 * m_b + (1 - beta1) * db
            v_b = beta2 * v_b + (1 - beta2) * db * db
            bias -= LR * (m_b / (1 - beta1 ** t)) / (np.sqrt(v_b / (1 - beta2 ** t)) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * dlin
            v_lin = beta2 * v_lin + (1 - beta2) * dlin * dlin
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * demb
            v_emb = beta2 * v_emb + (1 - beta2) * demb * demb
            emb -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)
    return bias, linear, emb


def evaluate(X, y, bias, linear, emb):
    logits = fm_forward(X, bias, linear, emb)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning
    n = X.shape[0]
    tune_size = n // 5
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]

    # hyperparameter search on tuning split
    best_D, best_acc = D_CANDIDATES[0], -1.0
    for D in D_CANDIDATES:
        bias, linear, emb = train_fm(X_train, y_train, d, D, TUNE_EPOCHS, np.random.default_rng(SEED))
        acc = evaluate(X_tune, y_tune, bias, linear, emb)
        if acc > best_acc:
            best_acc, best_D = acc, D

    # final training on all data
    full_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, linear, emb = train_fm(X, y, d, best_D, full_epochs, np.random.default_rng(SEED))

    # write weights.bin
    magic = 0x464D3231  # 'FM21'
    out = struct.pack("<4i", magic, d, best_D, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1).
 * Weights format: magic=0x464D3231, int32 d, D, C; float32 bias, linear[d*256], emb[d*256*D]. */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d <= 0 || D <= 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (1L + (long)d * 256 + (long)d * 256 * D);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *linear = p; p += (long)d * 256;
    const float *emb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * D);
    float *sum_v2 = malloc(sizeof(float) * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = bias;
        for (int j = 0; j < d; j++) score += linear[j * 256 + xi[j]];
        memset(sum_v, 0, D * sizeof(float));
        memset(sum_v2, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *v = emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) {
                float val = v[u];
                sum_v[u] += val;
                sum_v2[u] += val * val;
            }
        }
        for (int u = 0; u < D; u++) score += 0.5f * (sum_v[u] * sum_v[u] - sum_v2[u]);
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v); free(sum_v2);
    return 0;
}
```