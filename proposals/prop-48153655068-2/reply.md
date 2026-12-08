```hypothesis
Factorization Machine (FM) family for tabular classification. FMs model pairwise feature interactions via low-rank latent vectors, which are crucial for Adult where combinations like education-occupation strongly predict income. The model adds only O(d*k) parameters (d=14, k=8) and inference cost ~d*k operations, staying near linear-model speed. If dev accuracy does not exceed label-linear (0.8524) by ≥0.005, or if inference cost exceeds 2× label-linear, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D5442, d, C, k; float32 arrays: b[C], W_lin[d*256*C], V[d*256*k], W_int[k*C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori; could be tuned on last 20% of train.in)
K = 8                # latent dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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

    # Parameters
    b = np.zeros(C, np.float32)
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    W_int = rng.normal(0, 0.01, (K, C)).astype(np.float32)

    params = [b, W_lin, V, W_int]
    # Adam state: (m, v) for each param array
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward pass
            # Linear part: (B, C)
            lin = b + np.sum(W_lin[np.arange(d), Xb.T, :], axis=0)  # sum over j: W_lin[j, Xb[:,j], :]

            # Interaction part
            # For each factor f: sum_v = sum_j V[j, Xb[:,j], f]; sum_sq = sum_j V[j, Xb[:,j], f]^2
            sum_v = np.zeros((B, K), np.float32)
            sum_sq = np.zeros((B, K), np.float32)
            for j in range(d):
                vj = V[j, Xb[:, j], :]          # (B, K)
                sum_v += vj
                sum_sq += vj * vj
            I = 0.5 * (sum_v * sum_v - sum_sq)   # (B, K)
            inter = I @ W_int                    # (B, C)

            scores = lin + inter                 # (B, C)

            # Softmax cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)   # (B, C)

            # Gradients
            db = grad_scores.sum(axis=0)                     # (C,)
            dW_lin = np.zeros_like(W_lin)
            dV = np.zeros_like(V)
            dW_int = np.zeros_like(W_int)

            # Linear gradients: for each feature j, value v, class c
            for j in range(d):
                vals = Xb[:, j]
                for c in range(C):
                    np.add.at(dW_lin[j, :, c], vals, grad_scores[:, c])

            # Interaction gradients
            # dW_int[f, c] = sum_i grad_scores[i, c] * I[i, f]
            dW_int = grad_scores.T @ I                       # (C, K) -> transpose to (K, C)
            dW_int = dW_int.T

            # dV[j, v, f] += sum_{i: Xb[i,j]=v} grad_scores[i, c] * W_int[f, c] * (sum_v[i, f] - V[j, v, f])
            for j in range(d):
                vals = Xb[:, j]
                for f in range(K):
                    diff = sum_v[:, f] - V[j, vals, f]       # (B,)
                    for c in range(C):
                        g = grad_scores[:, c] * W_int[f, c] * diff
                        np.add.at(dV[j, :, f], vals, g)

            # L2 regularization
            db += L2 * b
            dW_lin += L2 * W_lin
            dV += L2 * V
            dW_int += L2 * W_int

            grads = [db, dW_lin, dV, dW_int]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    magic = 0x464D5442  # "BTMF" little-endian
    header = struct.pack("<4i", magic, d, C, K)
    out = header
    out += b.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += W_int.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (argmax).
 * Weights format: magic 0x464D5442, int32 d, C, k; float32 b[C], W_lin[d*256*C], V[d*256*k], W_int[k*C]. */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || d < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }

    long expected_floats = 1L*C + 1L*d*256*C + 1L*d*256*K + 1L*K*C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *b = p; p += C;
    const float *W_lin = p; p += 1L*d*256*C;
    const float *V = p; p += 1L*d*256*K;
    const float *W_int = p; // p += 1L*K*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_acc = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_sq = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear accumulator
        for (int c = 0; c < C; c++) lin_acc[c] = b[c];
        // Interaction accumulators
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            // Linear part
            const float *wlin = W_lin + (1L*j*256 + v) * C;
            for (int c = 0; c < C; c++) lin_acc[c] += wlin[c];
            // Interaction part: accumulate V[j, v, f]
            const float *vvec = V + (1L*j*256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = vvec[f];
                sum_v[f] += val;
                sum_sq[f] += val * val;
            }
        }

        // Compute scores
        for (int c = 0; c < C; c++) scores[c] = lin_acc[c];
        for (int f = 0; f < K; f++) {
            float I = 0.5f * (sum_v[f] * sum_v[f] - sum_sq[f]);
            for (int c = 0; c < C; c++) scores[c] += I * W_int[f * C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(lin_acc); free(sum_v); free(sum_sq); free(scores);
    return 0;
}
```