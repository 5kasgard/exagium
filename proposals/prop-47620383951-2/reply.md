```hypothesis
Family: label-fm (factorization machine). Adult has 14 quantized features; a rank‑8 FM captures pairwise interactions with O(d·k) inference, improving on linear models while staying fast. If dev accuracy ≤ 0.8524 (label‑linear) or CPU cost > 2× label‑linear, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed‑size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights: int32 magic 0x464D4C31, d, k, C; float32 linear[d][256], embed[d][256][k], bias."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsz = len(yb)

            # forward
            lin_part = np.zeros(bsz, dtype=np.float32)
            sum_emb = np.zeros((bsz, K), dtype=np.float32)
            sum_emb_sq = np.zeros((bsz, K), dtype=np.float32)
            for j in range(d):
                v = xb[:, j]
                lin_part += linear[j, v]
                e = embed[j, v]                 # (b, K)
                sum_emb += e
                sum_emb_sq += e * e
            fm = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            score = bias + lin_part + fm
            p = 1.0 / (1.0 + np.exp(-score))
            ds = (p - yb) / bsz                 # (b,)

            # gradients
            db = np.sum(ds)
            dlin = np.zeros_like(linear)
            demb = np.zeros_like(embed)

            for j in range(d):
                v = xb[:, j]
                # linear gradient
                np.add.at(dlin[j], v, ds)
                # embedding gradient
                e = embed[j, v]                 # (b, K)
                grad_e = ds[:, None] * (sum_emb - e)   # (b, K)
                np.add.at(demb[j], v, grad_e)

            # L2 regularization
            dlin += L2 * linear
            demb += L2 * embed
            db += L2 * bias

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_lin = beta1 * m_lin + (1 - beta1) * dlin
            v_lin = beta2 * v_lin + (1 - beta2) * dlin * dlin
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * demb
            v_emb = beta2 * v_emb + (1 - beta2) * demb * demb
            m_emb_hat = m_emb / (1 - beta1 ** t)
            v_emb_hat = v_emb / (1 - beta2 ** t)
            embed -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + eps)

            m_b = beta1 * m_b + (1 - beta1) * db
            v_b = beta2 * v_b + (1 - beta2) * db * db
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

    # write weights
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    size_t lin_sz = (size_t)d * 256;
    size_t emb_sz = (size_t)d * 256 * K;
    long expected = 16 + 4L * (lin_sz + emb_sz + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + lin_sz;
    const float bias = embed[emb_sz];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_part = 0.0f;
        memset(sum_emb, 0, sizeof(float) * K);
        memset(sum_emb_sq, 0, sizeof(float) * K);

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin_part += linear[(size_t)j * 256 + v];
            const float *e = embed + ((size_t)j * 256 + v) * K;
            for (int l = 0; l < K; l++) {
                float val = e[l];
                sum_emb[l] += val;
                sum_emb_sq[l] += val * val;
            }
        }

        float fm = 0.0f;
        for (int l = 0; l < K; l++) fm += sum_emb[l] * sum_emb[l] - sum_emb_sq[l];
        fm *= 0.5f;

        float score = bias + lin_part + fm;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```