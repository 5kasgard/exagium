```hypothesis
Family: label-fm (Factorization Machine on original 14 features).
Why: Adult has strong feature interactions (e.g., education×occupation, marital×sex) that linear models miss. FM captures all pairwise interactions via low-rank embeddings (k=8) with O(d·k) params and O(d·k) inference, adding minimal cost over label-linear. The 256-value per-feature encoding maps naturally to per-value embeddings.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or inference > 2× label-linear instructions/item.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic(0x464d3100), d, k, C; float32 bias, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 800000, 80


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
    assert C == 2

    rng = np.random.default_rng(SEED)
    # FM parameters: bias, linear weights w[j][v], embeddings V[j][v][f]
    w = (rng.normal(0, 0.01, (d, 256)) * 0.01).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K)) * 0.01).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, max(1, math.ceil(SAMPLES / n)))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Linear term: sum_j w[j, xb[:,j]]
            lin = np.sum(w[np.arange(d), xb.T], axis=0)  # (B,)

            # FM interaction term: 0.5 * ( (sum_j V_j)^2 - sum_j V_j^2 )
            # V_j for each sample: V[np.arange(d), xb[:,j], :] -> (d, B, K)
            Vj = V[np.arange(d), xb.T]  # (d, B, K)
            sum_V = np.sum(Vj, axis=0)          # (B, K)
            sum_V2 = np.sum(Vj * Vj, axis=0)    # (B, K)
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)  # (B,)

            logits = bias + lin + inter  # (B,)
            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (B,)

            # Gradients
            g_bias = np.mean(grad)
            # Linear weights gradient
            g_w = np.zeros_like(w)
            np.add.at(g_w, (np.arange(d)[:, None], xb.T), grad / B)
            g_w += L2 * w

            # Embedding gradients
            g_V = np.zeros_like(V)
            # For each feature j: grad_V[j, v, f] = sum_{i: xb[i,j]=v} grad[i] * (sum_V[i,f] - V[j,v,f])
            for j in range(d):
                vals = xb[:, j]  # (B,)
                # sum_V for each sample: (B, K)
                # V_j for each sample: V[j, vals, :] -> (B, K)
                V_j = V[j, vals]  # (B, K)
                diff = sum_V - V_j  # (B, K)
                # grad contribution: grad[i] * diff[i, f] for each f
                for f in range(K):
                    np.add.at(g_V[j, :, f], vals, grad * diff[:, f] / B)
            g_V += L2 * V

            t += 1
            # Adam updates
            mb = beta1 * mb + (1 - beta1) * g_bias
            vb = beta2 * vb + (1 - beta2) * g_bias * g_bias
            bias -= LR * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + eps)

            mw = beta1 * mw + (1 - beta1) * g_w
            vw = beta2 * vw + (1 - beta2) * g_w * g_w
            w -= LR * (mw / (1 - beta1 ** t)) / (np.sqrt(vw / (1 - beta2 ** t)) + eps)

            mV = beta1 * mV + (1 - beta1) * g_V
            vV = beta2 * vV + (1 - beta2) * g_V * g_V
            V -= LR * (mV / (1 - beta1 ** t)) / (np.sqrt(vV / (1 - beta2 ** t)) + eps)

    # Pack weights: magic, d, K, C; bias; w[d][256]; V[d][256][K]
    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += struct.pack("<f", bias)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;                     // 1
    const float *w = p; p += d * 256;      // d*256
    const float *V = p;                    // d*256*K

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = 0.0f;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += w[j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vjv[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float sv = sum_V[f];
            inter += 0.5f * (sv * sv - sum_V2[f]);
        }

        float logit = bias + lin + inter;
        float p1 = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (p1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```