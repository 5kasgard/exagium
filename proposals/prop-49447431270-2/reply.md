```hypothesis
Factorization Machine (label-fm) with per-feature-value embeddings captures pairwise interactions
that are known to matter in Adult (e.g., education × occupation, marital-status × relationship).
The model shares embeddings across classes and adds a linear term per class; with k=8 it has
~35k parameters. It should beat label-linear (0.8524) on dev accuracy while staying fast:
O(d²k) ≈ 700 FLOPs/item. If dev accuracy ≤ 0.853 or Ir/item > 1500, the approach fails.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot products via embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy. Exports: magic, d, k, C, bias[C], Wlin[d][256][C], V[d][256][k]."""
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: bias[C], Wlin[d,256,C], V[d,256,K]
    bias = np.zeros(C, np.float32)
    Wlin = np.zeros((d, 256, C), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    params = [bias, Wlin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]

            # Forward: scores [B, C]
            # Linear term: sum_j Wlin[j, xb[:,j], :]
            lin = np.zeros((len(idx), C), np.float32)
            for j in range(d):
                lin += Wlin[j, xb[:, j], :]

            # Pairwise term: sum_{j<l} dot(V[j,xj], V[l,xl]) -> shared across classes
            pair = np.zeros(len(idx), np.float32)
            for j in range(d):
                Vj = V[j, xb[:, j], :]      # [B, K]
                for l in range(j + 1, d):
                    Vl = V[l, xb[:, l], :]
                    pair += np.sum(Vj * Vl, axis=1)

            scores = bias + lin + pair[:, None]    # [B, C]

            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_scores = (probs / len(yb)).astype(np.float32)   # [B, C]

            # Gradients
            g_bias = grad_scores.sum(axis=0)
            g_Wlin = np.zeros_like(Wlin)
            g_V = np.zeros_like(V)

            # Linear gradients
            for j in range(d):
                for c in range(C):
                    np.add.at(g_Wlin[j, :, c], xb[:, j], grad_scores[:, c])

            # Embedding gradients: for each feature j, g_V[j, v, :] += sum_{l!=j} grad_pair * V[l, xl]
            # grad_pair is scalar per example (shared across classes)
            grad_pair = np.sum(grad_scores, axis=1)   # [B]
            for j in range(d):
                Vj = V[j, xb[:, j], :]      # [B, K]
                # Contribution from pairs where j is first index
                for l in range(j + 1, d):
                    Vl = V[l, xb[:, l], :]
                    gp = grad_pair[:, None] * Vl   # [B, K]
                    np.add.at(g_V[j], xb[:, j], gp)
                # Contribution from pairs where j is second index
                for l in range(j):
                    Vl = V[l, xb[:, l], :]
                    gp = grad_pair[:, None] * Vl
                    np.add.at(g_V[j], xb[:, j], gp)

            # L2 regularization on Wlin and V (not bias)
            g_Wlin += L2 * Wlin
            g_V += L2 * V

            grads = [g_bias, g_Wlin, g_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C, bias[C], Wlin[d*256*C], V[d*256*K]
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += Wlin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *Wlin = bias + C;
    const float *V = Wlin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *vj = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Linear term */
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = Wlin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        /* Pairwise term: sum_{j<l} dot(V[j,xj], V[l,xl]) */
        float pair = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *vj_ptr = V + ((long)j * 256 + xi[j]) * K;
            for (int l = j + 1; l < d; l++) {
                const float *vl_ptr = V + ((long)l * 256 + xi[l]) * K;
                float dot = 0.0f;
                for (int kk = 0; kk < K; kk++) dot += vj_ptr[kk] * vl_ptr[kk];
                pair += dot;
            }
        }
        for (int c = 0; c < C; c++) scores[c] += pair;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```