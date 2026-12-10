```hypothesis
We propose "label-fm", a factorization machine with per-feature-value embeddings (k=8). Adult's tabular data has strong pairwise interactions (e.g., education × occupation) that linear models miss. FMs capture these with O(d·k) inference cost, far cheaper than GBDT. If dev accuracy does not exceed label-linear's 0.8524, the interaction modeling is insufficient for this task.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x464D4C31, d, k, C; float32 linear[d][256], embed[d][256][k], bias."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 100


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
    assert C == 2, "FM binary only"
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    linear = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.array([0.0], dtype=np.float32)
    params = [linear, embed, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin_sum = np.zeros(bsz, np.float32)
            emb_sum = np.zeros((bsz, K), np.float32)
            emb_sq_sum = np.zeros((bsz, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                lin_sum += linear[j, v]
                e = embed[j, v]          # (bsz, K)
                emb_sum += e
                emb_sq_sum += e * e
            inter = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1)
            logits = lin_sum + inter + bias[0]
            probs = 1.0 / (1.0 + np.exp(-logits))
            # loss gradient wrt logits
            dlogit = probs - yb.astype(np.float32)   # (bsz,)

            # gradients
            lin_grad = np.zeros_like(linear)
            emb_grad = np.zeros_like(embed)
            bias_grad = np.mean(dlogit)

            for j in range(d):
                v = xb[:, j]
                np.add.at(lin_grad[j], v, dlogit)
                e = embed[j, v]          # (bsz, K)
                # d(inter)/de = dlogit[:,None] * (emb_sum - e)
                grad_e = dlogit[:, None] * (emb_sum - e)
                np.add.at(emb_grad[j], v, grad_e)

            # L2 regularization
            lin_grad += 2 * L2 * linear
            emb_grad += 2 * L2 * embed
            # bias no L2

            grads = [lin_grad, emb_grad, np.array([bias_grad], np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label-fm: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: one byte class (0/1). */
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
    if (C != 2 || k <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected_floats = 1L * d * 256 + 1L * d * 256 * k + 1;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + 1L * d * 256;
    const float *bias = embed + 1L * d * 256 * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * k);
    float *emb_sq_sum = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float lin_sum = bias[0];
        for (int j = 0; j < k; j++) { emb_sum[j] = 0.0f; emb_sq_sum[j] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *e = embed + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float val = e[u];
                emb_sum[u] += val;
                emb_sq_sum[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            inter += emb_sum[u] * emb_sum[u] - emb_sq_sum[u];
        }
        inter *= 0.5f;
        float logit = lin_sum + inter;
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```