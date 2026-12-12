```hypothesis
Family: label-fm (Factorization Machine with shared embeddings). 
Why: Adult has 14 heterogeneous features (ordinal + categorical) where pairwise interactions (e.g., education × occupation, capital-gain × hours) are known to be predictive. A degree-2 FM captures all pairwise interactions via low-rank embeddings (k=16) while keeping inference O(d·k) via the FM trick: 0.5*(||Σv||² - Σ||v||²). The per-value embedding tables (14×256×16) and linear weights (2×14×256) fit in ~250 KB, enabling fast C inference with simple accumulation loops. 
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear significantly, the interaction modeling or optimization is ineffective.
```

```python
"""Factorization Machine (degree 2, shared embeddings) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian): magic(0x464D31), d, k, C, bias[C], linear[C][d][256], emb[d][256][k] (all float32)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 16                # embedding dimension
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 50
SAMPLES = 300000      # similar to label-linear budget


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

    # Parameters: bias[C], linear[C, d, 256], emb[d, 256, K]
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    params = [bias, linear, emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = Xb.shape[0]

            # Forward
            scores = np.tile(bias, (B, 1))                 # (B, C)
            v_sum = np.zeros((B, K), np.float32)
            sq_sum = np.zeros(B, np.float32)
            for j in range(d):
                v = Xb[:, j]
                scores += linear[:, j, v].T                # (B, C)
                e = emb[j, v]                              # (B, K)
                v_sum += e
                sq_sum += np.sum(e * e, axis=1)
            inter = 0.5 * (np.sum(v_sum * v_sum, axis=1) - sq_sum)  # (B,)
            scores += inter[:, None]

            # Softmax + cross-entropy gradient
            max_s = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B                               # (B, C)

            # Gradients
            bias_grad = np.sum(grad_scores, axis=0)        # (C,)
            linear_grad = np.zeros_like(linear)
            emb_grad = np.zeros_like(emb)

            g_inter = np.sum(grad_scores, axis=1)          # (B,)

            for j in range(d):
                v = Xb[:, j]
                # linear gradient
                for c in range(C):
                    np.add.at(linear_grad[c, j], v, grad_scores[:, c])
                # embedding gradient
                e = emb[j, v]                              # (B, K)
                grad_emb = g_inter[:, None] * (v_sum - e)  # (B, K)
                for u in range(K):
                    np.add.at(emb_grad[j, :, u], v, grad_emb[:, u])

            # L2 regularization
            bias_grad += L2 * bias
            linear_grad += L2 * linear
            emb_grad += L2 * emb

            grads = [bias_grad, linear_grad, emb_grad]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record = d bytes (one per feature). Output = 1 byte class index (argmax). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 256 || d < 1 || d > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)C * 4 + (size_t)C * d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (size_t)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = (float *)malloc(sizeof(float) * K);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        scores[0] = bias[0]; scores[1] = bias[1];
        memset(v_sum, 0, sizeof(float) * K);
        float sq_sum = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_j = linear + j * 256;
            scores[0] += lin_j[v];
            scores[1] += lin_j[v + (size_t)C * d * 256];  // linear[1][j][v]

            const float *e = emb + (size_t)j * 256 * K + v * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                v_sum[u] += val;
                sq_sum += val * val;
            }
        }
        float v_sum_sq = 0.0f;
        for (int u = 0; u < K; u++) v_sum_sq += v_sum[u] * v_sum[u];
        float inter = 0.5f * (v_sum_sq - sq_sum);
        scores[0] += inter; scores[1] += inter;

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```