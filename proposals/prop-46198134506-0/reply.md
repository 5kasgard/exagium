```hypothesis
Family: label-fm (factorization machine with class-specific latent vectors).
Why: FMs capture pairwise feature interactions efficiently via low-rank embeddings, which suits tabular data with mixed ordinal/categorical features. The Adult dataset has 14 features (each 0-255), so a shared embedding per feature value across classes plus class-specific linear terms yields a compact model (d=14, k=8, C=2 → ~60k params). Expect higher accuracy than linear (0.8524) with inference cost close to linear (O(d·k) per item). Failure sign: dev accuracy ≤ label-linear or inference instructions > 2× label-linear.
```

```python
"""label-fm: Factorization Machine for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Encoding: each of the 14 input bytes is a category index 0..255.
Model: for each class c, score_c = bias_c + sum_j linear_c[j][x_j] +
       0.5 * sum_f ( (sum_j latent_c[j][x_j][f])^2 - sum_j latent_c[j][x_j][f]^2 )
Hyperparameters: k=8, lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  uint32 magic=0x464D3132, int32 d, int32 k, int32 C,
  float32 bias[C],
  float32 linear[C][d][256],
  float32 latent[C][d][256][k]"""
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    bias = np.zeros(C, np.float32)
    linear = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    latent = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    params = [bias, linear, latent]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Linear term: (C, B)
            lin_term = bias[:, None] + np.sum(linear[:, np.arange(d), xb.T], axis=1)  # (C, B)

            # Interaction term per class
            inter = np.zeros((C, B), np.float32)
            for c in range(C):
                # latent_c: (d, 256, K) -> gather to (B, d, K)
                lat = latent[c, np.arange(d), xb.T].transpose(1, 0, 2)  # (B, d, K)
                sum_v = lat.sum(axis=1)               # (B, K)
                sum_v_sq = (lat ** 2).sum(axis=1)     # (B, K)
                inter[c] = 0.5 * np.sum(sum_v ** 2 - sum_v_sq, axis=1)

            scores = lin_term + inter                   # (C, B)
            scores -= scores.max(axis=0, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=0, keepdims=True)  # (C, B)

            # Gradient of cross-entropy: probs - one_hot
            grad_scores = probs.copy()
            grad_scores[yb, np.arange(B)] -= 1.0
            grad_scores /= B  # (C, B)

            # Gradients
            g_bias = grad_scores.sum(axis=1)  # (C,)
            g_linear = np.zeros_like(linear)
            g_latent = np.zeros_like(latent)

            for c in range(C):
                g_linear[c, np.arange(d), xb.T] += grad_scores[c][:, None].T  # (d, 256) via scatter-add
                # latent gradient: for each feature j, each sample, each factor f
                # d(inter_c)/d(latent_c[j][v][f]) = (sum_v[f] - latent_c[j][v][f]) * grad_scores_c
                lat = latent[c, np.arange(d), xb.T].transpose(1, 0, 2)  # (B, d, K)
                sum_v = lat.sum(axis=1)[:, None, :]  # (B, 1, K)
                # (sum_v - lat) * grad_scores_c[:, None, None]
                g_lat = (sum_v - lat) * grad_scores[c][:, None, None]  # (B, d, K)
                # scatter-add into g_latent[c]
                np.add.at(g_latent[c], (np.arange(d)[:, None], xb.T, slice(None)), g_lat.transpose(1, 0, 2))

            # L2 regularization
            g_linear += L2 * linear
            g_latent += L2 * latent

            grads = [g_bias, g_linear, g_latent]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x464D3132
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (feature indices 0..255). Output record: 1 byte (class index 0 or 1).
 * Weights format (little-endian):
 *   uint32 magic=0x464D3132, int32 d, int32 k, int32 C,
 *   float32 bias[C],
 *   float32 linear[C][d][256],
 *   float32 latent[C][d][256][k] */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3132) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t k = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    if (C != 2 || d != 14 || k != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 16
        + C * sizeof(float)
        + C * d * 256 * sizeof(float)
        + C * d * 256 * k * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *bias = (const float*)(wb + 16);
    const float *linear = bias + C;
    const float *latent = linear + C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *sum_v = malloc(k * sizeof(float));
    float *sum_v_sq = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // Linear term
        for (int c = 0; c < C; c++) {
            const float *lin_c = linear + c * d * 256;
            for (int j = 0; j < d; j++) scores[c] += lin_c[j * 256 + xi[j]];
        }

        // Interaction term per class
        for (int c = 0; c < C; c++) {
            const float *lat_c = latent + c * d * 256 * k;
            memset(sum_v, 0, k * sizeof(float));
            memset(sum_v_sq, 0, k * sizeof(float));
            for (int j = 0; j < d; j++) {
                const float *v = lat_c + (j * 256 + xi[j]) * k;
                for (int f = 0; f < k; f++) {
                    float val = v[f];
                    sum_v[f] += val;
                    sum_v_sq[f] += val * val;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < k; f++) inter += 0.5f * (sum_v[f] * sum_v[f] - sum_v_sq[f]);
            scores[c] += inter;
        }

        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```