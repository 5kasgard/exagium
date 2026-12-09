```hypothesis
Factorization Machine (label-fm) models pairwise feature interactions via low-rank embeddings, crucial for tabular data like Adult (e.g., education×occupation). The FM trick computes interactions in O(d·K) not O(d²·K), keeping inference fast. With K=8 it should beat label-linear (0.8524) on dev; if it doesn't, the interactions aren't helping or K is too small.
```
```python
"""Factorization Machine for tabular classification: linear + pairwise interactions via embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: int32 magic 0x464D4C31, d, K, C; float32 bias[C], w[C][d][256], V[C][d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    rng = np.random.default_rng(SEED)

    # Parameters per class: bias[C], w[C][d][256], V[C][d][256][K]
    bias = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    # Adam state
    mb, mw, mV = np.zeros_like(bias), np.zeros_like(w), np.zeros_like(V)
    vb, vw, vV = np.zeros_like(bias), np.zeros_like(w), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx = np.arange(n)

    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]          # (B, d)
            yb = y[batch_idx]          # (B,)
            B = len(yb)

            # Forward pass: compute scores for each class
            # linear: (B, C) = sum_j w[c, j, xb[:,j]]
            linear = np.zeros((B, C), np.float32)
            for c in range(C):
                for j in range(d):
                    linear[:, c] += w[c, j, xb[:, j]]

            # FM interaction: 0.5 * sum_k (sum_j V_{c,j,x_j,k})^2 - sum_j V_{c,j,x_j,k}^2
            inter = np.zeros((B, C), np.float32)
            for c in range(C):
                sum_V = np.zeros((B, K), np.float32)
                sum_V2 = np.zeros((B, K), np.float32)
                for j in range(d):
                    V_j = V[c, j, xb[:, j], :]      # (B, K)
                    sum_V += V_j
                    sum_V2 += V_j * V_j
                inter[:, c] = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)

            scores = bias + linear + inter           # (B, C)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B                   # (B, C)

            # Gradients
            g_bias = grad_scores.sum(axis=0)          # (C,)
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            for c in range(C):
                g_sc = grad_scores[:, c]              # (B,)
                # linear grad
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(g_w[c, j], vals, g_sc)
                # FM grad
                # d(inter)/dV_{c,j,v,k} = g_sc * (sum_V_k - V_{c,j,v,k})
                # where sum_V_k = sum_{j'} V_{c,j',x_{j'},k}
                sum_V = np.zeros((B, K), np.float32)
                for j in range(d):
                    sum_V += V[c, j, xb[:, j], :]
                for j in range(d):
                    V_j = V[c, j, xb[:, j], :]        # (B, K)
                    grad_V_j = g_sc[:, None] * (sum_V - V_j)  # (B, K)
                    np.add.at(g_V[c, j], xb[:, j], grad_V_j)

            # L2 regularization
            g_bias += L2 * bias
            g_w += L2 * w
            g_V += L2 * V

            # Adam update
            t += 1
            for param, grad, m, v in [(bias, g_bias, mb, vb),
                                       (w, g_w, mw, vw),
                                       (V, g_V, mV, vV)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C; then bias[C], w[C][d][256], V[C][d][256][K]
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights: int32 magic=0x464D4C31, d, K, C; float32 bias[C], w[C][d][256], V[C][d][256][K]. */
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
    if (C < 1 || C > 256 || K < 1 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *w = bias + C;
    const float *V = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            // Linear part
            float lin = bias[c];
            const float *wc = w + (long)c * d * 256;
            for (int j = 0; j < d; j++) {
                lin += wc[(long)j * 256 + xi[j]];
            }

            // FM interaction
            const float *Vc = V + (long)c * d * 256 * K;
            memset(sum_V, 0, K * sizeof(float));
            memset(sum_V2, 0, K * sizeof(float));
            for (int j = 0; j < d; j++) {
                const float *Vj = Vc + ((long)j * 256 + xi[j]) * K;
                for (int kk = 0; kk < K; kk++) {
                    float v = Vj[kk];
                    sum_V[kk] += v;
                    sum_V2[kk] += v * v;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_V[kk];
                inter += 0.5f * (sv * sv - sum_V2[kk]);
            }
            scores[c] = lin + inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```