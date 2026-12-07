```hypothesis
Factorization Machine (FM) with K=4 latent dimensions per class. FMs capture pairwise feature interactions via low-rank factorization, critical for tabular data where combinations like education×occupation or marital-status×sex predict income. Adds only ~143KB weights and O(C·d·K) inference ops over linear baseline. If dev accuracy ≤ 0.853, interactions don't help this task.
```

```python
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    linear = np.zeros((C, d, 256), dtype=np.float32)
    emb = rng.uniform(-0.01, 0.01, (C, d, 256, K)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    params = [linear, emb, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(idx)

            logits = np.zeros((B, C), np.float32)
            sum_emb = np.zeros((B, C, K), np.float32)
            sum_emb_sq = np.zeros((B, C, K), np.float32)
            linear_sum = np.zeros((B, C), np.float32)

            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    linear_sum[:, c] += linear[c, j, vals]
                    e = emb[c, j, vals]
                    sum_emb[:, c] += e
                    sum_emb_sq[:, c] += e * e

            for c in range(C):
                logits[:, c] = bias[c] + linear_sum[:, c]
                inter = 0.5 * np.sum(sum_emb[:, c] ** 2 - sum_emb_sq[:, c], axis=1)
                logits[:, c] += inter

            max_logit = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dbias = np.sum(dlogits, axis=0)
            dlinear = np.zeros_like(linear)
            demb = np.zeros_like(emb)

            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(dlinear[c, j], vals, dlogits[:, c])
                    v = emb[c, j, vals]
                    diff = sum_emb[:, c] - v
                    grad = dlogits[:, c:c+1] * diff
                    np.add.at(demb[c, j], vals, grad)

            dlinear += L2 * linear
            demb += L2 * emb
            dbias += L2 * bias

            grads = [dlinear, demb, dbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x464D4C31
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * C * K);
    float *sum_emb_sq = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = bias[c];
            for (int l = 0; l < K; l++) {
                sum_emb[c * K + l] = 0.0f;
                sum_emb_sq[c * K + l] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            for (int c = 0; c < C; c++) {
                logits[c] += linear[((long)c * d + j) * 256 + val];
                const float *e = &emb[(((long)c * d + j) * 256 + val) * K];
                for (int l = 0; l < K; l++) {
                    float ev = e[l];
                    sum_emb[c * K + l] += ev;
                    sum_emb_sq[c * K + l] += ev * ev;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int l = 0; l < K; l++) {
                float se = sum_emb[c * K + l];
                inter += se * se - sum_emb_sq[c * K + l];
            }
            logits[c] += 0.5f * inter;
        }

        float max_logit = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > max_logit) max_logit = logits[c];
        float sum_exp = 0.0f;
        for (int c = 0; c < C; c++) sum_exp += expf(logits[c] - max_logit);

        unsigned char best = 0;
        float best_prob = expf(logits[0] - max_logit) / sum_exp;
        for (int c = 1; c < C; c++) {
            float prob = expf(logits[c] - max_logit) / sum_exp;
            if (prob > best_prob) {
                best_prob = prob;
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```