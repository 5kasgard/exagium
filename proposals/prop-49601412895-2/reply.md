```hypothesis
Family: label-fm (Factorization Machine with categorical embeddings).
Reason: Adult income has strong feature interactions (e.g., education × occupation, marital-status × relationship) that linear models miss. A factorization machine captures all pairwise interactions via low-rank embeddings (k=8) with only O(d·k) extra parameters, keeping inference fast. We train with Adam on the full 14-byte records, using the last 20% of train.in to pick k∈{4,8,16}, then retrain on all data.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 1500 Ir/item, the interaction gain does not justify the overhead.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encodes each of the 14 bytes as a categorical feature (0..255, 255=unseen).
Learns per-feature bias and k-dim embedding. Pairwise interactions via FM trick.
Tunes embedding size k on last 20% of train.in, then trains on all data.
Exports: magic 0x464D3132, d, k, C, bias[d][256], emb[d][256][k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 0.01, 1e-4, 64, 600000, 100
CANDIDATE_K = [4, 8, 16]  # tried on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(x_idx, bias, emb):
    """x_idx: (B, d) int32. Returns logits (B,)."""
    B, d = x_idx.shape
    k = emb.shape[2]
    # gather
    b = bias[np.arange(d), x_idx.T].T          # (B, d)
    e = emb[np.arange(d), x_idx.T].transpose(1, 0, 2)  # (B, d, k)
    linear = b.sum(axis=1)
    sum_e = e.sum(axis=1)                       # (B, k)
    sum_e2 = (e * e).sum(axis=1)
    inter = 0.5 * ((sum_e * sum_e) - sum_e2).sum(axis=1)
    return linear + inter


def train_fm(X, y, k, rng, steps):
    n, d = X.shape
    bias = np.zeros((d, 256), np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    # Adam state
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)
    m_e, v_e = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            b = bias[:, xb.T].T                 # (B, d)
            e = emb[:, xb.T].transpose(1, 0, 2) # (B, d, k)
            linear = b.sum(axis=1)
            sum_e = e.sum(axis=1)
            sum_e2 = (e * e).sum(axis=1)
            inter = 0.5 * ((sum_e * sum_e) - sum_e2).sum(axis=1)
            logit = linear + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)  # (B,)
            # gradients
            g_bias = np.zeros_like(bias)
            g_emb = np.zeros_like(emb)
            # bias gradient: add grad per feature per category
            for j in range(d):
                np.add.at(g_bias[j], xb[:, j], grad)
            # embedding gradient: grad * (sum_e - e[:,j,:])
            for j in range(d):
                term = grad[:, None] * (sum_e - e[:, j, :])  # (B, k)
                np.add.at(g_emb[j], xb[:, j], term)
            # L2
            g_bias += L2 * bias
            g_emb += L2 * emb
            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, g, m, v in [(bias, g_bias, m_b, v_b), (emb, g_emb, m_e, v_e)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return bias, emb


def evaluate(X, y, bias, emb):
    logit = fm_forward(X, bias, emb)
    pred = (logit > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    n_tune = n // 5
    X_main, y_main = X[:-n_tune], y[:-n_tune]
    X_tune, y_tune = X[-n_tune:], y[-n_tune:]
    steps_main = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_main)))
    steps_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    best_k, best_acc = 8, -1.0
    for k in CANDIDATE_K:
        bias, emb = train_fm(X_main, y_main, k, np.random.default_rng(SEED), steps_main)
        acc = evaluate(X_tune, y_tune, bias, emb)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # retrain on all data
    bias, emb = train_fm(X, y, best_k, np.random.default_rng(SEED), steps_full)
    # write weights
    magic, d, k, C = 0x464D3132, d, best_k, C
    header = struct.pack("<4i", magic, d, k, C)
    body = bias.astype("<f4").tobytes() + emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x464D3132, int32 d, k, C; float32 bias[d][256], emb[d][256][k] (LE). */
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
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *emb = bias + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float linear = 0.0f;
        for (int u = 0; u < k; u++) sum_e[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *bj = bias + (long)j * 256 + v;
            linear += *bj;
            const float *ej = emb + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) sum_e[u] += ej[u];
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) inter += sum_e[u] * sum_e[u];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *ej = emb + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) inter -= ej[u] * ej[u];
        }
        inter *= 0.5f;
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_e);
    return 0;
}
```