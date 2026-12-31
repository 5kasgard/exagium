```hypothesis
Factorization Machine (FM) with small embeddings captures pairwise feature interactions crucial for tabular data like Adult, while remaining extremely fast at inference (O(d·k) with d=14, k=4). It should beat the linear baseline by modeling interactions between categorical fields (e.g., education×occupation) and ordinal×categorical crosses. If dev accuracy does not exceed label-linear's 0.8524 by at least 0.005, the added complexity is not justified.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C; float32 global_bias, bias[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 4                 # embedding size
LR = 0.01
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 20
SAMPLE_CAP = 600000   # same sample budget as label-linear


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    n, d = X.shape
    C = card["classes"]          # 2
    rng = np.random.default_rng(SEED)

    # Parameters: global bias, bias per feature-value, embedding per feature-value
    global_bias = np.float32(0.0)
    bias = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, size=(d, 256, K))).astype(np.float32)

    # Adam state
    m_gb, v_gb = 0.0, 0.0
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLE_CAP / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)

            # ----- forward -----
            # bias term
            b_term = global_bias + bias[np.arange(d), xb.T].sum(axis=0)          # (b,)
            # embeddings: (b, d, K)
            e = emb[np.arange(d), xb.T].transpose(1, 0, 2)
            sum_e = e.sum(axis=1)                 # (b, K)
            sum_e2 = (e * e).sum(axis=1)          # (b, K)
            inter = 0.5 * ((sum_e * sum_e - sum_e2).sum(axis=1))                # (b,)
            logits = b_term + inter                # (b,)

            # binary logistic loss gradient w.r.t logits
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb).astype(np.float32)    # (b,)

            # ----- backward -----
            # global bias
            g_gb = grad_logit.mean()
            # bias table
            g_bias = np.zeros_like(bias)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_bias[j], vals, grad_logit)
            g_bias /= len(idx)
            # embedding table
            g_emb = np.zeros_like(emb)
            # For each feature j, we need sum_{l!=j} emb[l, val_l] per example
            # Efficiently: sum_e_all = sum_e (b, K); then for feature j, sum_other = sum_e_all - e[:, j, :]
            sum_e_all = sum_e                               # (b, K)
            for j in range(d):
                vals = xb[:, j]                             # (b,)
                sum_other = sum_e_all - e[:, j, :]          # (b, K)
                # gradient for emb[j, vals, :] is grad_logit[:, None] * sum_other
                # accumulate
                for b in range(len(idx)):
                    g_emb[j, vals[b]] += grad_logit[b] * sum_other[b]
            g_emb /= len(idx)

            # L2 regularization on bias and emb (not global_bias)
            g_bias += L2 * bias
            g_emb += L2 * emb

            # ----- Adam update -----
            t += 1
            # global bias
            m_gb = beta1 * m_gb + (1 - beta1) * g_gb
            v_gb = beta2 * v_gb + (1 - beta2) * g_gb * g_gb
            m_hat = m_gb / (1 - beta1 ** t)
            v_hat = v_gb / (1 - beta2 ** t)
            global_bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ----- write weights -----
    # magic, d, K, C
    header = struct.pack("<4i", 0x464D3130, d, K, C)
    # global_bias, bias table, emb table
    out = header
    out += struct.pack("<f", global_bias)
    out += bias.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K < 1 || K > 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float global_bias = p[0];
    const float *bias = p + 1;
    const float *emb = p + 1 + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = malloc(sizeof(float) * K);
    float *sum_e2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = global_bias;
        memset(sum_e, 0, K * sizeof(float));
        memset(sum_e2, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            logit += bias[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = e[f];
                sum_e[f] += val;
                sum_e2[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            logit += 0.5f * (sum_e[f] * sum_e[f] - sum_e2[f]);
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```