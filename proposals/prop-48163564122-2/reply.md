```hypothesis
Family: label-fm (Factorization Machine for tabular data).
Why: All 14 features are quantized to 256 bins. A factorization machine captures pairwise feature interactions with O(d*k) inference cost (d=14, k=16) by learning an embedding per feature-value. This is richer than linear (label-linear) but far cheaper than GBDT/MLP. The task has known feature interactions (e.g., education × occupation).
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000, the FM is not justified.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Encodes every feature as categorical with 256 values (ordinal keep their bin order).
Model: per-class bias, linear weights [C, d, 256], embeddings [C, d, 256, k].
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: int32 magic 0x464D4C31, d, k, C; float32 bias[C], linear[C][d][256], emb[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 16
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: bias[C], linear[C, d, 256], emb[C, d, 256, K]
    bias = np.zeros(C, np.float32)
    linear = (rng.uniform(-1, 1, (C, d, 256)) * math.sqrt(6.0 / (d * 256))).astype(np.float32)
    emb = (rng.uniform(-1, 1, (C, d, 256, K)) * math.sqrt(6.0 / (d * 256))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            # linear part: (C, B)
            lin_scores = np.zeros((C, B), np.float32)
            for c in range(C):
                # gather linear weights for each feature: (d, B) -> sum over d -> (B,)
                lin_scores[c] = linear[c, np.arange(d), xb.T].sum(axis=0)

            # FM part: (C, B)
            fm_scores = np.zeros((C, B), np.float32)
            for c in range(C):
                # embeddings for batch: (B, d, K)
                e = emb[c, np.arange(d), xb.T].transpose(1, 0, 2)  # (B, d, K)
                emb_sum = e.sum(axis=1)                 # (B, K)
                emb_sq_sum = (e * e).sum(axis=1)        # (B, K)
                fm_scores[c] = 0.5 * ((emb_sum * emb_sum - emb_sq_sum).sum(axis=1))

            scores = bias[:, None] + lin_scores + fm_scores   # (C, B)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=0, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=0, keepdims=True)  # (C, B)
            probs[yb, np.arange(B)] -= 1.0
            probs /= B  # (C, B)

            # Gradients
            g_bias = probs.sum(axis=1)  # (C,)

            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)

            for c in range(C):
                pc = probs[c]  # (B,)
                # linear gradient: for each feature j, value v, add pc[i] where xb[i,j]==v
                # We can do a scatter add.
                for j in range(d):
                    vals = xb[:, j]  # (B,)
                    np.add.at(g_lin[c, j], vals, pc)

                # embedding gradient: for each feature j, value v, factor u:
                # sum_i pc[i] * (emb_sum[i,u] - emb[c,j,v,u])
                # emb_sum is (B, K)
                for j in range(d):
                    vals = xb[:, j]  # (B,)
                    for u in range(K):
                        # term = pc * (emb_sum[:,u] - emb[c,j,vals,u])
                        term = pc * (emb_sum[:, u] - emb[c, j, vals, u])
                        np.add.at(g_emb[c, j, :, u], vals, term)

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (np.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # emb
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            emb -= LR * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)

            # L2 regularization (weight decay)
            bias *= (1 - LR * L2)
            linear *= (1 - LR * L2)
            emb *= (1 - LR * L2)

    # Write weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (argmax of C scores). */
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
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size: 16 + 4*(C + C*d*256 + C*d*256*K)
    long expected = 16 + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = (float *)malloc(sizeof(float) * K);
    float *emb_sq_sum = (float *)malloc(sizeof(float) * K);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            // linear part
            for (int j = 0; j < d; j++) {
                scores[c] += linear[((long)c * d + j) * 256 + xi[j]];
            }
            // FM part
            memset(emb_sum, 0, sizeof(float) * K);
            memset(emb_sq_sum, 0, sizeof(float) * K);
            for (int j = 0; j < d; j++) {
                const float *e = emb + (((long)c * d + j) * 256 + xi[j]) * K;
                for (int u = 0; u < K; u++) {
                    float val = e[u];
                    emb_sum[u] += val;
                    emb_sq_sum[u] += val * val;
                }
            }
            float fm = 0.0f;
            for (int u = 0; u < K; u++) {
                fm += emb_sum[u] * emb_sum[u] - emb_sq_sum[u];
            }
            scores[c] += 0.5f * fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_sum); free(emb_sq_sum); free(scores);
    return 0;
}
```