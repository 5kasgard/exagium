```hypothesis
Factorization Machine (FM) with per-feature-value embeddings captures pairwise interactions crucial for Adult (e.g., education×occupation). With d=14, k=8 embeddings, inference costs ~14²·8 ≈ 1.6k FLOPs/item, far below GBDT/MLP. Trained with Adam on logistic loss, tuned on last 20% of train. If dev accuracy ≤ 0.8524 (label-linear), the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Embedding size k chosen on tuning split (last 20%), then retrained on all.
Weights format: int32 magic 0x464D5442, d, k, C; float32 bias, linear[d][256], embed[d][256][k] (C=2 for binary)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 0.01, 1e-4, 64, 600000, 100
K_GRID = [4, 8, 16]  # embedding sizes to try on tuning split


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
    logits = np.full(n, bias, np.float32)
    # linear term
    for j in range(d):
        logits += linear[j, X[:, j]]
    # pairwise interactions
    for j in range(d):
        ej = embed[j, X[:, j]]  # (n, k)
        for l in range(j + 1, d):
            el = embed[l, X[:, l]]
            logits += np.sum(ej * el, axis=1)
    return logits


def train_fm(X, y, k, rng, n_iter):
    d = X.shape[1]
    bias = 0.0
    linear = np.zeros((d, 256), np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    n = X.shape[0]
    for _ in range(n_iter):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            logits = fm_forward(xb, bias, linear, embed, k)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (B,)
            # gradients
            g_bias = grad.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if not np.any(mask):
                        continue
                    g_lin[j, v] = grad[mask].mean()
            for j in range(d):
                ej = embed[j, xb[:, j]]  # (B, k)
                for l in range(j + 1, d):
                    el = embed[l, xb[:, l]]
                    g = grad[:, None] * el  # (B, k)
                    np.add.at(g_emb[j], xb[:, j], g)
                    g = grad[:, None] * ej
                    np.add.at(g_emb[l], xb[:, l], g)
            # L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * embed
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            lr_t = LR * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
            bias -= lr_t * m_bias / (np.sqrt(v_bias) + 1e-8)
            linear -= lr_t * m_lin / (np.sqrt(v_lin) + 1e-8)
            embed -= lr_t * m_emb / (np.sqrt(v_emb) + 1e-8)
    return bias, linear, embed


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = X.shape[0]
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = K_GRID[0], -1.0
    n_iter = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_X)))

    for k in K_GRID:
        rng_k = np.random.default_rng(SEED + k)  # deterministic per k
        bias, linear, embed = train_fm(train_X, train_y, k, rng_k, n_iter)
        logits = fm_forward(tune_X, bias, linear, embed, k)
        pred = (logits > 0).astype(np.float32)
        acc = (pred == tune_y).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k

    # retrain on full data with best_k
    rng_full = np.random.default_rng(SEED + best_k)
    bias, linear, embed = train_fm(X, y, best_k, rng_full, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))

    # save weights
    d = X.shape[1]
    C = 2
    magic = 0x464D5442  # 'FMTB'
    header = struct.pack("<4i", magic, d, best_k, C)
    out = bytearray(header)
    out.extend(struct.pack("<f", bias))
    out.extend(linear.astype("<f4").tobytes())
    out.extend(embed.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float (*linear)[256] = (const float (*)[256])p; p += d * 256;
    const float (*embed)[256] = (const float (*)[256])p; /* embed[d][256][k] */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        for (int j = 0; j < d; j++) logit += linear[j][xi[j]];
        for (int j = 0; j < d; j++) {
            const float *ej = embed[j * 256 + xi[j]];
            for (int l = j + 1; l < d; l++) {
                const float *el = embed[l * 256 + xi[l]];
                for (int u = 0; u < k; u++) logit += ej[u] * el[u];
            }
        }
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```