```hypothesis
Family: label-fm (Factorization Machine for tabular label tasks).
Why: Adult has strong pairwise feature interactions (e.g., education×occupation) that linear models miss. A low-rank FM (k=8) captures these with O(d·k) inference cost, staying near label-linear's speed.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, k, C=2; float32 bias, linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

K_CHOICES = [4, 8, 16]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    lin = bias + np.sum(linear[np.arange(d), X], axis=1)  # (n,)
    sum_emb = np.zeros((n, k), np.float32)
    sum_emb_sq = np.zeros((n, k), np.float32)
    for j in range(d):
        e = embed[j, X[:, j]]           # (n, k)
        sum_emb += e
        sum_emb_sq += e * e
    inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    return lin + inter


def train_fm(X, y, k, epochs, rng):
    n, d = X.shape
    # init
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), np.float32)
    embed = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            lin_term = bias + np.sum(linear[np.arange(d), xb], axis=1)
            sum_emb = np.zeros((len(idx), k), np.float32)
            sum_emb_sq = np.zeros((len(idx), k), np.float32)
            for j in range(d):
                e = embed[j, xb[:, j]]
                sum_emb += e
                sum_emb_sq += e * e
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            logits = lin_term + inter
            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (batch,)
            # gradients
            g_bias = grad.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                g_lin[j, vals] += grad
                # embedding grad: (sum_emb - e) * grad[:, None]
                e = embed[j, vals]
                g_emb[j, vals] += (sum_emb - e) * grad[:, None]
            g_lin /= len(idx)
            g_emb /= len(idx)
            # L2
            g_lin += L2 * linear
            g_emb += L2 * embed
            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (math.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # embed
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            embed -= LR * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)
    return bias, linear, embed


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n, d = X.shape
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, split)))
    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        bias, lin, emb = train_fm(X_tr, y_tr, k, epochs, rng)
        logits = fm_forward(X_va, bias, lin, emb, k)
        preds = (logits > 0).astype(np.int64)
        acc = (preds == y_va).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k
            best_params = (bias, lin, emb)
    # retrain on full data
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, lin, emb = train_fm(X, y, best_k, epochs_full, rng)
    # write weights
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, best_k, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += lin.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Weights: magic 0x464D4C31, d, k, C=2; float32 bias, linear[d][256], embed[d][256][k].
 * Output: one byte per record (class 0 or 1). */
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
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_emb_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float lin = bias;
        memset(sum_emb, 0, sizeof(float) * k);
        memset(sum_emb_sq, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += linear[(long)j * 256 + v];
            const float *e = embed + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float val = e[u];
                sum_emb[u] += val;
                sum_emb_sq[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            float s = sum_emb[u];
            inter += s * s - sum_emb_sq[u];
        }
        inter *= 0.5f;
        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```