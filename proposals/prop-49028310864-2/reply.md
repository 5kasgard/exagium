```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where combinations of categorical features (e.g., education×occupation) strongly predict income. With a small embedding dimension (k=8), FM adds only ~130KB to the linear model and computes in O(d·k) per item, staying fast. If dev accuracy does not exceed label-linear (0.8524), the interaction modeling is ineffective for this task.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D3130, d, k, C; float32 w0, w[d*256], V[d*256][k] (row-major)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori, no tuning split used)
K = 8                 # embedding dimension
SEED = 1
LR = 0.01
BATCH = 256
SAMPLES = 200000      # total samples to see (approx epochs = ceil(SAMPLES / n))
MAX_EPOCHS = 50
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x464D3130    # 'FM10'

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
    assert C == 2, "FM binary only"
    n = X.shape[0]

    # Feature space: each of d columns has 256 possible values
    num_feats = d * 256
    rng = np.random.default_rng(SEED)

    # Parameters
    w0 = np.float32(0.0)
    w = np.zeros(num_feats, dtype=np.float32)
    V = (rng.normal(0, 0.01, (num_feats, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    # Convert labels to float32 0/1
    y_f = y.astype(np.float32)

    # Precompute feature indices for each sample: (n, d)
    idx = X.astype(np.int32) + (np.arange(d, dtype=np.int32) * 256)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            bsz = len(batch_idx)
            if bsz == 0:
                continue
            idx_b = idx[batch_idx]          # (bsz, d)
            y_b = y_f[batch_idx]            # (bsz,)

            # Gather weights and embeddings for active features
            w_b = w[idx_b]                  # (bsz, d)
            V_b = V[idx_b]                  # (bsz, d, K)

            # Linear part
            linear = w0 + w_b.sum(axis=1)   # (bsz,)

            # Interaction part: 0.5 * sum_f ( (sum_j V_jf)^2 - sum_j V_jf^2 )
            sum_V = V_b.sum(axis=1)         # (bsz, K)
            sum_V_sq = (V_b**2).sum(axis=1) # (bsz, K)
            interaction = 0.5 * ((sum_V**2 - sum_V_sq).sum(axis=1))  # (bsz,)

            logit = linear + interaction
            p = 1.0 / (1.0 + np.exp(-logit))   # sigmoid
            grad = p - y_b                     # (bsz,)  dL/dlogit

            # Gradients for w0, w, V
            g_w0 = grad.mean()
            # w gradient: each active feature gets grad_i
            g_w = np.zeros_like(w)
            np.add.at(g_w, idx_b.ravel(), np.repeat(grad, d) / bsz)
            # V gradient: for each active feature j in sample i, g_V = grad_i * (sum_V_i - V_ij)
            # sum_V_i is (bsz, K), need to broadcast to (bsz, d, K)
            g_V = np.zeros_like(V)
            # Compute per-sample per-feature gradient
            factor = grad[:, None, None] * (sum_V[:, None, :] - V_b)  # (bsz, d, K)
            np.add.at(g_V, idx_b.ravel(), factor.reshape(-1, K) / bsz)

            t += 1
            # Adam updates
            # w0
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * g_w0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - BETA1**t)
            v_w0_hat = v_w0 / (1 - BETA2**t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + EPS)

            # w
            m_w = BETA1 * m_w + (1 - BETA1) * g_w
            v_w = BETA2 * v_w + (1 - BETA2) * g_w * g_w
            m_w_hat = m_w / (1 - BETA1**t)
            v_w_hat = v_w / (1 - BETA2**t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + EPS)

            # V
            m_V = BETA1 * m_V + (1 - BETA1) * g_V
            v_V = BETA2 * v_V + (1 - BETA2) * g_V * g_V
            m_V_hat = m_V / (1 - BETA1**t)
            v_V_hat = v_V / (1 - BETA2**t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + EPS)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d from weights). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    int num_feats = d * 256;
    long expected = 16 + 4L + 4L * num_feats + 4L * (long)num_feats * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *w = p; p += num_feats;
    const float *V = p; /* p += num_feats * K; */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int f = 0; f < K; f++) sum_V[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            linear += w[idx];
            const float *v = V + (long)idx * K;
            for (int f = 0; f < K; f++) sum_V[f] += v[f];
        }

        float interaction = 0.0f;
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            const float *v = V + (long)idx * K;
            for (int f = 0; f < K; f++) {
                float diff = sum_V[f] - v[f];
                interaction += v[f] * diff;
            }
        }
        interaction *= 0.5f;

        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```