```hypothesis
Family: label-fm (Factorization Machine). Captures pairwise feature interactions via low-rank embeddings (k=8), ideal for tabular data with mixed categorical/ordinal columns. Inference is O(d*k) with simple vector ops, faster than MLP. Beats label-linear (0.8524) on accuracy if interactions matter; fails if dev accuracy ≤ 0.8524 or ns/item > 221 (label-mlp16).
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Input: 14 bytes (0-255 per column).
Model: bias[C] + linear[d,256,C] + FM interaction with embeddings V[d,256,k] and projection U[k,C].
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # params: L[d,256,C], V[d,256,k], U[k,C], bias[C]
    L = (rng.uniform(-1, 1, (d, 256, C)) * math.sqrt(6.0 / (256 * C))).astype(np.float32)
    V = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)
    U = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [L, V, U, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            # linear part: [bsz, C]
            lin = bias + np.sum(L[np.arange(d)[:, None], xb.T], axis=0).T  # [bsz, C]

            # FM interaction
            # V_x: [bsz, d, K]
            V_x = V[np.arange(d)[:, None], xb.T].transpose(1, 0, 2)
            S = V_x.sum(axis=1)          # [bsz, K]
            Q = (V_x * V_x).sum(axis=1)  # [bsz, K]
            I = 0.5 * (S * S - Q)        # [bsz, K]
            inter = I @ U                 # [bsz, C]

            scores = lin + inter          # [bsz, C]

            # softmax + grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_scores = (probs / bsz).astype(np.float32)  # [bsz, C]

            # gradients
            g_bias = grad_scores.sum(axis=0)  # [C]
            g_L = np.zeros_like(L)
            np.add.at(g_L, (np.arange(d)[:, None], xb.T, slice(None)), grad_scores.T[:, :, None])  # [d,256,C]
            g_U = I.T @ grad_scores           # [K, C]
            # g_V: for each example, each feature, each factor: grad_scores @ U[f] * (S_f - V_x)
            # [bsz, d, K] * [bsz, K] -> need broadcasting
            dI_dV = S[:, None, :] - V_x       # [bsz, d, K]
            g_V = np.zeros_like(V)
            # grad_scores [bsz, C] @ U.T [C, K] = [bsz, K] -> [bsz, 1, K]
            g_factor = grad_scores @ U.T      # [bsz, K]
            g_V_x = g_factor[:, None, :] * dI_dV  # [bsz, d, K]
            np.add.at(g_V, (np.arange(d)[:, None], xb.T), g_V_x.transpose(1, 0, 2))

            grads = [g_L, g_V, g_U, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t); v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # write weights: magic, d, K, C; then L, V, U, bias (all float32 little-endian)
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, K, C)
    out += L.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax). */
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
    long expected = 16L
        + 4L * d * 256 * C          // L
        + 4L * d * 256 * K          // V
        + 4L * K * C                // U
        + 4L * C;                   // bias
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *L = p; p += d * 256 * C;
    const float *V = p; p += d * 256 * K;
    const float *U = p; p += K * C;
    const float *bias = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * K);
    float *Q = malloc(sizeof(float) * K);
    float *I = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // linear + bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *Lj = L + (j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += Lj[c];
        }

        // FM interaction
        for (int f = 0; f < K; f++) { S[f] = 0.0f; Q[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *Vj = V + (j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = Vj[f];
                S[f] += v;
                Q[f] += v * v;
            }
        }
        for (int f = 0; f < K; f++) I[f] = 0.5f * (S[f] * S[f] - Q[f]);
        for (int c = 0; c < C; c++) {
            float acc = 0.0f;
            for (int f = 0; f < K; f++) acc += I[f] * U[f * C + c];
            scores[c] += acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```