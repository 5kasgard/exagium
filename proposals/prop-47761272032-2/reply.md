```hypothesis
Family: label-fm (Field-aware Factorization Machine on per-column byte values).
Adult has strong feature interactions (education×occupation, marital×relationship); FM captures pairwise interactions with O(d·k) params (d=14, k=4 → ~72 KB), far smaller than MLP.
Beats linear by modeling interactions; matches MLP16 accuracy at lower CPU cost (no hidden layer, just 91 dot-products of len 4).
Fails if dev accuracy ≤ label-linear (0.8524) or Ir/item > 2× label-linear (~1400).
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-column embeddings (linear) + per-column factor vectors (pairwise interactions).
Exported as: int32 magic 0x464D0001, d, k, C; float32 E[d][256]; float32 V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    # E: (d, 256) linear embeddings, V: (d, 256, K) factor vectors
    E = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Gather embeddings and factors
            Eb = np.stack([E[j, xb[:, j]] for j in range(d)], axis=1)   # (B, d)
            Vb = np.stack([V[j, xb[:, j]] for j in range(d)], axis=1)   # (B, d, K)

            # Linear term
            linear = Eb.sum(axis=1)                                      # (B,)

            # Interaction term via FM trick: 0.5 * (|sum v|^2 - sum |v|^2)
            S = Vb.sum(axis=1)                                           # (B, K)
            S2 = (Vb * Vb).sum(axis=1)                                   # (B, K)
            inter = 0.5 * ((S * S - S2).sum(axis=1))                     # (B,)

            logit = linear + inter                                       # (B,)
            p = 1.0 / (1.0 + np.exp(-logit))                             # (B,)
            g = (p - yb).astype(np.float32)                              # (B,)

            # Gradients
            gE = np.zeros_like(E)
            gV = np.zeros_like(V)

            # Linear gradients: dL/dE[j][v] = sum_{i: x_i[j]=v} g_i
            for j in range(d):
                np.add.at(gE[j], xb[:, j], g)

            # Factor gradients: dL/dV[j][v] = sum_{i: x_i[j]=v} g_i * (S_i - V[j][v])
            for j in range(d):
                Vj_x = V[j, xb[:, j]]                    # (B, K)
                # S_i - V[j][x_i[j]] for each sample
                diff = S - Vj_x                          # (B, K)
                # g_i[:,None] * diff_i
                grad = g[:, None] * diff                 # (B, K)
                np.add.at(gV[j], xb[:, j], grad)

            # L2 regularization
            gE += L2 * E
            gV += L2 * V

            # Adam update
            t += 1
            # E
            mE = BETA1 * mE + (1 - BETA1) * gE
            vE = BETA2 * vE + (1 - BETA2) * (gE * gE)
            mE_hat = mE / (1 - BETA1 ** t)
            vE_hat = vE / (1 - BETA2 ** t)
            E -= LR * mE_hat / (np.sqrt(vE_hat) + EPS)

            # V
            mV = BETA1 * mV + (1 - BETA1) * gV
            vV = BETA2 * vV + (1 - BETA2) * (gV * gV)
            mV_hat = mV / (1 - BETA1 ** t)
            vV_hat = vV / (1 - BETA2 ** t)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + EPS)

    # Save weights
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, C)
    out = header + E.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Field-aware Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (0 or 1).
 * Weights: int32 magic 0x464D0001, d, k, C; float32 E[d][256]; float32 V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 16 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *V = E + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float S[16], S2[16];  // K <= 16

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear term
        float linear = 0.0f;
        for (int j = 0; j < d; j++)
            linear += E[(long)j * 256 + xi[j]];

        // Interaction term: 0.5 * sum_f (S_f^2 - S2_f)
        for (int f = 0; f < K; f++) { S[f] = 0.0f; S2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                S[f]  += vf;
                S2[f] += vf * vf;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += S[f] * S[f] - S2[f];
        inter *= 0.5f;

        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```