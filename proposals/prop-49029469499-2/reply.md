```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings). 
Why: Adult income prediction benefits from feature interactions (e.g., education × occupation). A factorization machine models all pairwise interactions via low-rank embeddings (k=4) per class, adding only ~140 KB to the linear model. It should beat label-linear (0.8524) by capturing interactions while staying far cheaper than label-gbdt (7570 Ir/item). 
Failure signal: If dev accuracy ≤ 0.8524 or Ir/item > 2000, the model does not justify its complexity.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Exports: magic 0x464D4C31, d, k, C; then per feature j:
  linear weights [256, C] (float32), embeddings [256, k, C] (float32); finally bias [C]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: W_lin[d, 256, C], V_emb[d, 256, K, C], bias[C]
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V_emb = rng.normal(0, 0.01, (d, 256, K, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_V = np.zeros_like(V_emb); v_V = np.zeros_like(V_emb)
    m_b = np.zeros_like(bias); v_b = np.zeros_like(bias)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward: compute logits (b, C)
            logits = np.zeros((b, C), np.float32)
            # We'll also store intermediate values for backward
            S = np.zeros((b, K, C), np.float32)   # sum_j v_j per class
            v_vals = np.zeros((b, d, K, C), np.float32)  # v_j per feature per class

            for c in range(C):
                # linear term
                lin = np.zeros(b, np.float32)
                for j in range(d):
                    lin += W_lin[j, xb[:, j], c]
                # interaction term
                # gather embeddings for this class: (b, d, K)
                v_c = V_emb[np.arange(d), xb.T, :, c].transpose(1, 0, 2)  # (b, d, K)
                v_vals[:, :, :, c] = v_c
                S_c = v_c.sum(axis=1)                 # (b, K)
                S[:, :, c] = S_c
                sum_sq = (S_c ** 2).sum(axis=1)       # (b,)
                sq_sum = (v_c ** 2).sum(axis=(1, 2))  # (b,)
                inter = 0.5 * (sum_sq - sq_sum)
                logits[:, c] = lin + inter + bias[c]

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient w.r.t logits
            grad_logits = probs.copy()
            grad_logits[np.arange(b), yb] -= 1.0
            grad_logits /= b  # (b, C)

            # Backward
            grad_bias = grad_logits.sum(axis=0)  # (C,)
            grad_W = np.zeros_like(W_lin)
            grad_V = np.zeros_like(V_emb)

            for c in range(C):
                g = grad_logits[:, c]  # (b,)
                # linear weights gradient
                for j in range(d):
                    # g is added to W_lin[j, xb[:,j], c]
                    np.add.at(grad_W[j, :, c], xb[:, j], g)
                # embedding gradient
                # d(inter)/dv_j = S_c - v_j
                # v_vals[:, j, :, c] is (b, K)
                # S[:, :, c] is (b, K)
                diff = S[:, :, c] - v_vals[:, :, :, c]  # (b, d, K)
                # scale by g[:, None, None]
                scaled_diff = diff * g[:, None, None]   # (b, d, K)
                # accumulate into grad_V
                for j in range(d):
                    np.add.at(grad_V[j, :, :, c], xb[:, j], scaled_diff[:, j, :])

            # L2 regularization
            grad_W += L2 * W_lin
            grad_V += L2 * V_emb
            grad_bias += L2 * bias

            # Adam update
            t += 1
            for param, grad, m, v in [
                (W_lin, grad_W, m_W, v_W),
                (V_emb, grad_V, m_V, v_V),
                (bias, grad_bias, m_b, v_b)
            ]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # Magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    # Per feature: linear[256, C], embeddings[256, K, C]
    for j in range(d):
        out += W_lin[j].astype("<f4").tobytes()          # (256, C)
        out += V_emb[j].astype("<f4").tobytes()          # (256, K, C)
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Factorization Machine with per-class embeddings (k=4). */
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
    if (C < 1 || C > 256 || K < 1 || K > 16) { fprintf(stderr, "bad params\n"); return 3; }

    // Expected floats: d * (256*C + 256*K*C) + C
    long expected_floats = (long)d * (256L * C + 256L * K * C) + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    // Layout: for each feature j: W_lin[256][C], V_emb[256][K][C]; then bias[C]
    const float *W_lin = p;
    const float *V_emb = p + (long)d * 256 * C;
    const float *bias = V_emb + (long)d * 256 * K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float logits[2];  // C <= 2 for this task
    float sum_v[2][16];   // max K=16, C=2
    float sum_v2[2][16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = bias[c];
            for (int u = 0; u < K; u++) { sum_v[c][u] = 0.0f; sum_v2[c][u] = 0.0f; }
        }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            // linear term
            for (int c = 0; c < C; c++) {
                logits[c] += W_lin[((long)j * 256 + val) * C + c];
            }
            // embeddings
            const float *v_ptr = V_emb + ((long)j * 256 + val) * K * C;
            for (int c = 0; c < C; c++) {
                for (int u = 0; u < K; u++) {
                    float v = v_ptr[u * C + c];
                    sum_v[c][u] += v;
                    sum_v2[c][u] += v * v;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                inter += sum_v[c][u] * sum_v[c][u] - sum_v2[c][u];
            }
            logits[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```