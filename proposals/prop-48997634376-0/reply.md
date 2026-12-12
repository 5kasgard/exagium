```hypothesis
Family: label-fm (Factorization Machine classifier). Optdigits 8x8 pixels have strong local pairwise interactions (strokes, curves) that linear models miss. A degree-2 FM with rank k=8 captures all pairwise interactions in O(d*k) time (d=64) via shared factorization vectors V and class-specific interaction weights U, adding only ~1k extra multiply-adds per item over linear. Expect >0.97 dev accuracy at ~15k Ir/item (beating label-linear 0.961/5k and approaching label-mlp16 0.977/8.7k). Failure: if dev accuracy ≤0.962 or Ir/item >25k, pairwise interactions don't help or implementation is inefficient.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items (ordinal features).
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: per-byte z-score tables (like label-linear). Model: linear + FM pairwise (rank k).
Score_c = b_c + sum_j f_j * W[j][c] + sum_l U[c][l] * 0.5 * ( (sum_j V[j][l]*f_j)^2 - sum_j V[j][l]^2*f_j^2 )
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Exports: magic 0x464D3130, d, k, C; float32 tables[d][256], W[d][C], b[C], V[d][k], U[C][k]."""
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Build per-byte z-score tables for each feature (ordinal only per card)
    tables = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X_bytes[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        tables[j] = ((np.arange(256, dtype=np.float64) - mu) / sd).astype(np.float32)

    # Encode training data
    X = tables[np.arange(d), X_bytes.T].T.astype(np.float32)  # (n, d)
    n = X.shape[0]

    # Parameters
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (d, K)) * math.sqrt(6.0 / d)).astype(np.float32)
    U = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / (C + K))).astype(np.float32)
    params = [W, b, V, U]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)

            # Forward
            linear = x @ W + b                      # (B, C)
            xV = x @ V                              # (B, K)
            xV2 = (x * x) @ (V * V)                 # (B, K)
            inter = 0.5 * (xV * xV - xV2)           # (B, K)
            scores = linear + inter @ U.T           # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores, dtype=np.float32)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Gradients
            grad_W = x.T @ grad_scores + L2 * W
            grad_b = grad_scores.sum(axis=0)
            grad_U = inter.T @ grad_scores + L2 * U
            # grad_V: dL/dV = x.T @ (grad_scores @ U * xV - grad_scores @ U * V * x^2?) 
            # d(inter_l)/dV[j][l] = x_j * (xV_l - V[j][l] * x_j)
            # So grad_V[j][l] = sum_i x_ij * (grad_scores_i @ U[:,l]) * (xV_il - V[j][l] * x_ij)
            g_inter = grad_scores @ U                    # (B, K)
            xV_minus_Vx = xV[:, None, :] - V[None, :, :] * x[:, :, None]  # (B, d, K)
            grad_V = np.einsum('bi,bik,bk->jk', x, xV_minus_Vx, g_inter) / len(yy)
            grad_V = grad_V.astype(np.float32) + L2 * V

            grads = [grad_W, grad_b, grad_V, grad_U]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Header: magic, d, k, C (4 int32)
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += tables.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class (argmax).
 * Weights format: magic 0x464D3130, d, k, C; float32 tables[d][256], W[d][C], b[C], V[d][k], U[C][k] */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256          // tables
        + 4L * d * C            // W
        + 4L * C                // b
        + 4L * d * k            // V
        + 4L * C * k;           // U
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *tables = (const float *)(hd + 4);
    const float *W = tables + (long)d * 256;
    const float *b = W + (long)d * C;
    const float *V = b + C;
    const float *U = V + (long)d * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xV = (float *)malloc(sizeof(float) * k);
    float *xV2 = (float *)malloc(sizeof(float) * k);
    float *inter = (float *)malloc(sizeof(float) * k);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // Linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *trow = tables + (long)j * 256 + xi[j];
            float f = *trow;
            for (int c = 0; c < C; c++) scores[c] += f * W[(long)j * C + c];
        }

        // FM interaction
        for (int l = 0; l < k; l++) { xV[l] = 0.0f; xV2[l] = 0.0f; }
        for (int j = 0; j < d; j++) {
            float f = tables[(long)j * 256 + xi[j]];
            float f2 = f * f;
            for (int l = 0; l < k; l++) {
                float v = V[(long)j * k + l];
                xV[l] += v * f;
                xV2[l] += v * v * f2;
            }
        }
        for (int l = 0; l < k; l++) inter[l] = 0.5f * (xV[l] * xV[l] - xV2[l]);

        for (int c = 0; c < C; c++) {
            float add = 0.0f;
            for (int l = 0; l < k; l++) add += inter[l] * U[(long)c * k + l];
            scores[c] += add;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```