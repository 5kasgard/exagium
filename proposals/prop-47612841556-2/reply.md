```hypothesis
Family: label-fm (Factorization Machine, degree 2).  
Why: The Adult dataset has strong pairwise interactions (e.g., education × occupation, marital-status × relationship). A degree-2 FM captures all pairwise feature interactions via low-rank embeddings (K=8), adding only ~30k parameters vs. linear's ~3k, while inference stays O(d²K) ≈ 14²×8 = 1568 multiply-adds — far cheaper than GBT or MLP.  
Failure signal: If dev accuracy ≤ 0.8524 (linear) or instructions/item > 2500 (2× linear), the FM does not justify its complexity.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0x464D3132, d, K, C
  float32 bias
  float32 linear[d*256]
  float32 embed[d*256*K]   # row-major: feature, value, factor
"""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, MAX_EPOCHS, PATIENCE = 1, 0.01, 1e-4, 64, 30, 5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]

    # split: first 80% train, last 20% validation (file order)
    split = int(0.8 * n)
    idx = np.arange(n)
    tr_idx, va_idx = idx[:split], idx[split:]

    rng = np.random.default_rng(SEED)
    # parameters
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(batch_x):
        # batch_x: (B, d) uint8
        B = batch_x.shape[0]
        logit = np.full(B, bias, dtype=np.float32)
        # linear term
        for i in range(d):
            logit += linear[i, batch_x[:, i]]
        # pairwise interactions: 0.5 * ( (sum_v)^2 - sum(v^2) )
        sum_v = np.zeros((B, K), dtype=np.float32)
        for i in range(d):
            sum_v += embed[i, batch_x[:, i]]
        inter = 0.5 * (np.sum(sum_v * sum_v, axis=1) - np.sum(np.sum(embed[i, batch_x[:, i]] ** 2 for i in range(d)), axis=0))
        logit += inter
        return logit

    def backward(batch_x, grad_logit):
        # grad_logit: (B,) dL/dlogit
        B = batch_x.shape[0]
        nonlocal bias, linear, embed, m_bias, v_bias, m_lin, v_lin, m_emb, v_emb, t
        # bias
        g_bias = np.sum(grad_logit)
        # linear
        g_lin = np.zeros_like(linear)
        for i in range(d):
            np.add.at(g_lin[i], batch_x[:, i], grad_logit)
        # embeddings
        g_emb = np.zeros_like(embed)
        # precompute sum of embeddings for each example
        sum_v = np.zeros((B, K), dtype=np.float32)
        for i in range(d):
            sum_v += embed[i, batch_x[:, i]]
        for i in range(d):
            vi = embed[i, batch_x[:, i]]  # (B, K)
            # d inter / d vi = sum_v - vi
            grad_vi = grad_logit[:, None] * (sum_v - vi)  # (B, K)
            np.add.at(g_emb[i], batch_x[:, i], grad_vi)

        # Adam update
        t += 1
        # bias
        m_bias = beta1 * m_bias + (1 - beta1) * g_bias
        v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
        m_hat = m_bias / (1 - beta1 ** t)
        v_hat = v_bias / (1 - beta2 ** t)
        bias -= LR * (m_hat / (np.sqrt(v_hat) + eps) + L2 * bias)

        # linear
        m_lin = beta1 * m_lin + (1 - beta1) * g_lin
        v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
        m_hat = m_lin / (1 - beta1 ** t)
        v_hat = v_lin / (1 - beta2 ** t)
        linear -= LR * (m_hat / (np.sqrt(v_hat) + eps) + L2 * linear)

        # embed
        m_emb = beta1 * m_emb + (1 - beta1) * g_emb
        v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
        m_hat = m_emb / (1 - beta1 ** t)
        v_hat = v_emb / (1 - beta2 ** t)
        embed -= LR * (m_hat / (np.sqrt(v_hat) + eps) + L2 * embed)

    best_acc, best_epoch, best_params = -1.0, 0, None
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), BATCH):
            batch = tr_idx[order[s:s + BATCH]]
            logit = forward(X[batch])
            # logistic loss gradient: p - y
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - y[batch]).astype(np.float32)
            backward(X[batch], grad)

        # validation accuracy
        va_logit = forward(X[va_idx])
        va_pred = (va_logit > 0).astype(np.int64)
        acc = np.mean(va_pred == y[va_idx])
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best_params = (bias.copy(), linear.copy(), embed.copy())
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on full data for best_epoch epochs
    bias, linear, embed = best_params
    # reset Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch = order[s:s + BATCH]
            logit = forward(X[batch])
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - y[batch]).astype(np.float32)
            backward(X[batch], grad)

    # pack weights
    magic, d_out, K_out, C_out = 0x464D3132, d, K, C
    header = struct.pack("<4i", magic, d_out, K_out, C_out)
    w_bytes = header
    w_bytes += np.array([bias], dtype="<f4").tobytes()
    w_bytes += linear.astype("<f4").tobytes()
    w_bytes += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(w_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: 1 byte class index (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x464D3132, d, K, C
 *   float32 bias
 *   float32 linear[d*256]
 *   float32 embed[d*256*K]
 */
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1 || d > 256 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *vi = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        // linear term
        for (int j = 0; j < d; j++) logit += linear[(long)j * 256 + xi[j]];

        // pairwise interactions: 0.5 * ( (sum_v)^2 - sum(v^2) )
        memset(sum_v, 0, sizeof(float) * K);
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = e[f];
                sum_v[f] += v;
                sum_sq += v * v;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_v[f] * sum_v[f];
        inter = 0.5f * (inter - sum_sq);
        logit += inter;

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(sum_v);
    free(vi);
    return 0;
}
```