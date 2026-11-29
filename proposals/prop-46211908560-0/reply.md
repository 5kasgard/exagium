```hypothesis
Family: label-fm (Factorization Machine). Treats all 14 binned features as categorical (256 values each) with shared K=8 embeddings per (feature,value) and class-specific linear weights. Captures all pairwise feature interactions (e.g., education×occupation) efficiently via factorization. Trained with Adam on softmax loss, L2=1e-4. Expects >0.855 dev accuracy (beating label-linear's 0.8524) at ~2x linear inference cost. Fails if accuracy ≤0.8524 or Ir/item >1500.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
All features treated as categorical (256 values). Shared K-dim embeddings + class-specific linear weights.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights: magic 0x464D3100, d, K, C; float32 W[d][256][C], V[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D3100  # "FM1\0" little-endian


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

    # Parameters: W[d, 256, C], V[d, 256, K]
    W = np.zeros((d, 256, C), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Linear term: (B, C)
            linear = np.zeros((B, C), dtype=np.float32)
            for f in range(d):
                linear += W[f, xb[:, f], :]

            # Interaction term: (B,)
            # For each k: S_k = sum_f V[f, x[f], k]; interaction = 0.5 * sum_k (S_k^2 - sum_f V[f,x[f],k]^2)
            S = np.zeros((B, K), dtype=np.float32)
            S_sq = np.zeros((B, K), dtype=np.float32)
            for f in range(d):
                Vf = V[f, xb[:, f], :]  # (B, K)
                S += Vf
                S_sq += Vf * Vf
            interaction = 0.5 * np.sum(S * S - S_sq, axis=1)  # (B,)

            # Scores: (B, C)
            scores = linear + interaction[:, None]

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)  # (B, C)

            # Gradients
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)

            # dW[f, v, c] = sum_{b: xb[b,f]=v} grad_scores[b, c]
            for f in range(d):
                np.add.at(grad_W[f], xb[:, f], grad_scores)

            # dV[f, v, k] = sum_{b: xb[b,f]=v} grad_interaction[b] * (S[b,k] - V[f,v,k])
            grad_interaction = grad_scores.sum(axis=1)  # (B,)
            for f in range(d):
                Vf = V[f, xb[:, f], :]  # (B, K)
                # (B, K) * (B, 1) -> (B, K)
                gV = (S - Vf) * grad_interaction[:, None]
                np.add.at(grad_V[f], xb[:, f], gV)

            # L2 regularization
            grad_W += L2 * W
            grad_V += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)

            mV = beta1 * mV + (1 - beta1) * grad_V
            vV = beta2 * vV + (1 - beta2) * grad_V * grad_V
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + eps)

    # Write weights
    # Magic, d, K, C (int32)
    hdr = struct.pack("<4i", MAGIC, d, K, C)
    # W: (d, 256, C) -> flat little-endian float32
    # V: (d, 256, K) -> flat
    out = hdr + W.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: magic 0x464D3100, int32 d, K, C; float32 W[d][256][C], V[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear term
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int f = 0; f < d; f++) {
            const float *Wf = W + ((long)f * 256 + xi[f]) * C;
            for (int c = 0; c < C; c++) scores[c] += Wf[c];
        }

        // Interaction term
        for (int kk = 0; kk < K; kk++) S[kk] = 0.0f;
        for (int f = 0; f < d; f++) {
            const float *Vf = V + ((long)f * 256 + xi[f]) * K;
            for (int kk = 0; kk < K; kk++) S[kk] += Vf[kk];
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sum_f_V = 0.0f, sum_f_V_sq = 0.0f;
            for (int f = 0; f < d; f++) {
                float v = V[((long)f * 256 + xi[f]) * K + kk];
                sum_f_V += v;
                sum_f_V_sq += v * v;
            }
            interaction += 0.5f * (sum_f_V * sum_f_V - sum_f_V_sq);
        }
        for (int c = 0; c < C; c++) scores[c] += interaction;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```