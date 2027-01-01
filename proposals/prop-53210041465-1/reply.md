```hypothesis
We propose "label-ffm", a Field-aware Factorization Machine. Each of the 14 fields (all quantized to 256 values) gets a learned embedding vector of size k=4. Pairwise interactions are modeled via dot products of these embeddings, computed in O(d·k) time using the FM trick (sum^2 - sum_of_squares). A linear term per field-value and a class bias complete the model. Training uses multinomial logistic loss with Adam (lr=0.01, L2=1e-4, batch=256, epochs=20, seed=1). On this tabular data with mixed categorical/ordinal features, FFM captures cross-field interactions more effectively than a linear model while remaining far cheaper than GBDT at inference. We expect dev accuracy >0.8664 at ~2000 instructions/item. If dev accuracy ≤0.86 or cost >5000 instructions/item, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# hyperparameters (chosen on tuning split, then fixed)
K = 4            # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    return exp / exp.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    # parameters per class: bias[C], linear[C, d*256], emb[C, d*256, K]
    rng = np.random.default_rng(SEED)
    bias = np.zeros(C, dtype=np.float32)
    linear = (rng.normal(0, 0.01, (C, d * 256)) * 0.01).astype(np.float32)
    emb = (rng.normal(0, 0.01, (C, d * 256, K)) * 0.01).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (bs, d)
            yb = y[idx]          # (bs,)
            bs = len(yb)

            # forward
            # linear part: (bs, C)
            lin_scores = np.zeros((bs, C), dtype=np.float32)
            for c in range(C):
                for j in range(d):
                    idxs = xb[:, j] + j * 256
                    lin_scores[:, c] += linear[c, idxs]

            # FM interaction part
            # sum_emb: (bs, C, K), sum_emb_sq: (bs, C, K)
            sum_emb = np.zeros((bs, C, K), dtype=np.float32)
            sum_emb_sq = np.zeros((bs, C, K), dtype=np.float32)
            for c in range(C):
                for j in range(d):
                    idxs = xb[:, j] + j * 256
                    e = emb[c, idxs]          # (bs, K)
                    sum_emb[:, c] += e
                    sum_emb_sq[:, c] += e * e
            interaction = 0.5 * (sum_emb * sum_emb - sum_emb_sq).sum(axis=2)  # (bs, C)

            scores = bias + lin_scores + interaction

            # softmax and gradient
            probs = softmax(scores)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs  # dL/dscores

            # gradients
            g_bias = probs.sum(axis=0)                     # (C,)
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)

            for c in range(C):
                # linear gradient
                for j in range(d):
                    idxs = xb[:, j] + j * 256
                    np.add.at(g_lin[c], idxs, probs[:, c])

                # embedding gradient
                # d(interaction)/d emb_{j,v,k} = probs_c * (sum_emb_c,k - emb_{j,v,k})
                for j in range(d):
                    idxs = xb[:, j] + j * 256
                    # sum_emb for this class: (bs, K)
                    se = sum_emb[:, c]          # (bs, K)
                    # emb for these indices: (bs, K)
                    e_vals = emb[c, idxs]
                    # grad contribution: probs[:, c, None] * (se - e_vals)
                    grad_emb = probs[:, c, None] * (se - e_vals)  # (bs, K)
                    np.add.at(g_emb[c], idxs, grad_emb)

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * (g_lin * g_lin)
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * (m_hat / (np.sqrt(v_hat) + eps) + L2 * linear)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (g_emb * g_emb)
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * (m_hat / (np.sqrt(v_hat) + eps) + L2 * emb)

    # write weights.bin
    # magic "FFM1" = 0x314D4646 little-endian
    magic = 0x314D4646
    header = struct.pack("<4i", magic, d, K, C)
    out = bytearray()
    out += header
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
    if (nw < 16 || hd[0] != 0x314D4646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * C * (1 + (long)d * 256 * (1 + K));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * C * K);
    float *sum_emb_sq = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int kk = 0; kk < K; kk++) {
                sum_emb[c * K + kk] = 0.0f;
                sum_emb_sq[c * K + kk] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            int base = j * 256 + v;
            for (int c = 0; c < C; c++) {
                scores[c] += linear[(long)c * d * 256 + base];
                const float *e = emb + ((long)c * d * 256 + base) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk];
                    sum_emb[c * K + kk] += val;
                    sum_emb_sq[c * K + kk] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float s = sum_emb[c * K + kk];
                float sq = sum_emb_sq[c * K + kk];
                inter += 0.5f * (s * s - sq);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```