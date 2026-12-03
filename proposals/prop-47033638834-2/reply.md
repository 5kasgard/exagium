```hypothesis
Family: label-fm (Factorization Machine degree-2 with k=4). Treats all 14 columns as categorical (256 values each) to capture pairwise interactions (e.g., education×occupation) critical for income prediction. O(d·k) inference (d=14, k=4) is cheaper than MLP while modeling non-linearities linear models miss. Expected dev accuracy > 0.855 (beats label-linear 0.8524) at ~1500 Ir/item. Fails if accuracy ≤ 0.855 or Ir/item > 2000.
```
```python
"""Factorization Machine (degree-2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D3231, d, k, C; float32 linear[d][256][C], embed[d][256][k][C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # One-hot per column-value: feature index = j*256 + v
    # Linear weights: (d, 256, C)
    # Embeddings: (d, 256, K, C)
    linear = (rng.uniform(-0.01, 0.01, (d, 256, C)) * math.sqrt(6.0 / (d * 256))).astype(np.float32)
    embed = (rng.uniform(-0.01, 0.01, (d, 256, K, C)) * math.sqrt(6.0 / (d * 256))).astype(np.float32)

    params = [linear, embed]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = xi.shape[0]

            # Forward
            lin_out = np.zeros((B, C), np.float32)
            sum_v = np.zeros((B, C, K), np.float32)
            sum_v2 = np.zeros((B, C, K), np.float32)
            for j in range(d):
                v = xi[:, j]                     # (B,)
                lin_out += linear[j, v, :]       # (B, C)
                e = embed[j, v, :, :]            # (B, K, C)
                sum_v += e.transpose(0, 2, 1)    # (B, C, K)
                sum_v2 += (e * e).transpose(0, 2, 1)

            inter = 0.5 * ((sum_v * sum_v - sum_v2).sum(axis=2))  # (B, C)
            scores = lin_out + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = (probs / B).astype(np.float32)   # (B, C)

            # Gradients
            grad_linear = np.zeros_like(linear)
            grad_embed = np.zeros_like(embed)

            for j in range(d):
                v = xi[:, j]                     # (B,)
                # dL/dlinear[j,v,c] = sum_b grad_scores[b,c] * 1(v_b==v)
                for c in range(C):
                    np.add.at(grad_linear[j, :, c], v, grad_scores[:, c])

                # dL/dembed[j,v,f,c] = sum_b grad_scores[b,c] * (sum_v[b,c,f] - embed[j,v,f,c])
                e = embed[j, v, :, :]            # (B, K, C)
                # sum_v is (B, C, K), need (B, K, C) for broadcasting
                sv = sum_v.transpose(0, 2, 1)    # (B, K, C)
                diff = sv - e                    # (B, K, C)
                g = grad_scores[:, None, :]      # (B, 1, C)
                grad_e = g * diff                # (B, K, C)
                for c in range(C):
                    for f in range(K):
                        np.add.at(grad_embed[j, :, f, c], v, grad_e[:, f, c])

            # L2 regularization
            grad_linear += L2 * linear
            grad_embed += L2 * embed

            # Adam update
            t += 1
            grads = [grad_linear, grad_embed]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_ = state[i]
                m *= 0.9; m += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C, linear, embed
    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree-2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per column). Output: 1 byte class index (argmax). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v2 = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = 0.0f;
            for (int f = 0; f < K; f++) {
                sum_v[c * K + f] = 0.0f;
                sum_v2[c * K + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_jv = linear + ((long)j * 256 + v) * C;
            const float *emb_jv = embed + ((long)j * 256 + v) * K * C;
            for (int c = 0; c < C; c++) {
                scores[c] += lin_jv[c];
                for (int f = 0; f < K; f++) {
                    float e = emb_jv[f * C + c];
                    sum_v[c * K + f] += e;
                    sum_v2[c * K + f] += e * e;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_v[c * K + f];
                inter += 0.5f * (sv * sv - sum_v2[c * K + f]);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```