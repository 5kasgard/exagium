```hypothesis
Family: label-fm (Factorization Machine). The Adult dataset has 14 mixed ordinal/categorical features where pairwise interactions (e.g., education×occupation, marital-status×relationship) are highly predictive. A Factorization Machine learns a k-dimensional embedding per feature value and computes all pairwise interactions via the efficient 0.5*(||Σv_i||² - Σ||v_i||²) identity, giving O(d·k) inference cost. With k=16 this yields ~500 FMAs/item (well below GBDT's 7570 Ir/item) while capturing interactions that linear models miss. If dev accuracy ≤0.8664 or Ir/item ≥2000, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, numpy+stdlib only.
Exports: int32 magic 0x464D31, d, k, C; float32 bias, linear[d*256], embed[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-2, 1e-4, 64, 600000, 100
K_CHOICES = [4, 8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, bias, linear, embed, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # Linear part
    lin = bias + np.sum(linear[X, np.arange(d)], axis=1)  # linear is (d, 256)
    # Interaction part via FM trick
    # embed: (d, 256, k) -> gather to (n, d, k)
    v = embed[np.arange(d), X.T].transpose(1, 0, 2)  # (n, d, k)
    sum_v = v.sum(axis=1)                 # (n, k)
    sum_v2 = (v * v).sum(axis=(1, 2))     # (n,)
    inter = 0.5 * ((sum_v * sum_v).sum(axis=1) - sum_v2)
    return lin + inter

def train_fm(X, y, k, rng, n_epochs):
    n, d = X.shape
    C = 2
    # Init
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    params = [bias, linear, embed]
    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # Forward
            v = embed[np.arange(d), xb.T].transpose(1, 0, 2)  # (b, d, k)
            sum_v = v.sum(axis=1)                 # (b, k)
            sum_v2 = (v * v).sum(axis=(1, 2))     # (b,)
            inter = 0.5 * ((sum_v * sum_v).sum(axis=1) - sum_v2)
            lin = bias + np.sum(linear[np.arange(d), xb.T], axis=1)
            logit = lin + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)    # (b,)
            # Gradients
            g_bias = grad.mean()
            # Linear grad: for each feature j, scatter grad to linear[j, val]
            g_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_lin[j], xb[:, j], grad)
            g_lin /= BATCH
            g_lin += L2 * linear
            # Embedding grad
            g_emb = np.zeros_like(embed)
            # d(inter)/dv_i = sum_v - v_i
            # grad_inter = grad[:, None] * (sum_v[:, None, :] - v)  # (b, d, k)
            grad_inter = grad[:, None, None] * (sum_v[:, None, :] - v)
            for j in range(d):
                np.add.at(g_emb[j], xb[:, j], grad_inter[:, j, :])
            g_emb /= BATCH
            g_emb += L2 * embed
            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat = m_bias / (1 - 0.9 ** t)
            v_hat = v_bias / (1 - 0.999 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            m_hat = m_lin / (1 - 0.9 ** t)
            v_hat = v_lin / (1 - 0.999 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # embed
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            m_hat = m_emb / (1 - 0.9 ** t)
            v_hat = v_emb / (1 - 0.999 ** t)
            embed -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return bias, linear, embed

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    d = card["input"]["bytes"]
    n = X_all.shape[0]
    # Tuning split: last 20% in file order
    val_size = n // 5
    X_train, X_val = X_all[:-val_size], X_all[-val_size:]
    y_train, y_val = y_all[:-val_size], y_all[-val_size:]
    rng = np.random.default_rng(SEED)
    best_k, best_acc = K_CHOICES[0], -1.0
    n_epochs_tune = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
    for k in K_CHOICES:
        bias, linear, embed = train_fm(X_train, y_train, k, np.random.default_rng(SEED), n_epochs_tune)
        logits = fm_forward(X_val, bias, linear, embed, k)
        preds = (logits > 0).astype(np.int64)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k
    # Retrain on all data with best_k
    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, linear, embed = train_fm(X_all, y_all, best_k, np.random.default_rng(SEED), n_epochs_full)
    # Write weights
    MAGIC = 0x464D31
    C = card["classes"]
    out = struct.pack("<4i", MAGIC, d, best_k, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias[0];
        // Linear part
        for (int j = 0; j < d; j++) logit += linear[j * 256 + xi[j]];
        // Interaction part via FM trick
        memset(sum_v, 0, sizeof(float) * k);
        float sum_v2 = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *v = embed + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float val = v[f];
                sum_v[f] += val;
                sum_v2 += val * val;
            }
        }
        float sum_v_sq = 0.0f;
        for (int f = 0; f < k; f++) sum_v_sq += sum_v[f] * sum_v[f];
        logit += 0.5f * (sum_v_sq - sum_v2);
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v);
    return 0;
}
```