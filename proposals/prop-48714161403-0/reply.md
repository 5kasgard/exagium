```hypothesis
Family: label-fm (Factorization Machine, rank-8). Captures pairwise pixel interactions crucial for digit shapes with O(C*d*k) params (~5.8K) and inference cost. Complementary to linear (no interactions) and MLP (different inductive bias). If dev accuracy <= 0.9613 (label-linear), pairwise interactions at this rank are insufficient for this task.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: per-byte z-score (ordinal). FM with rank k=8. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: int32 magic 0x464D31, d, k, C; float32 mu[d], sd[d], bias[C], w[C][d], V[C][d][k]."""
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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-feature z-score (all ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    n = Z.shape[0]
    # Parameters
    bias = np.zeros(C, np.float32)
    w = (rng.uniform(-1, 1, (C, d)) * math.sqrt(6.0 / d)).astype(np.float32)
    V = (rng.uniform(-1, 1, (C, d, K)) * math.sqrt(6.0 / d)).astype(np.float32)

    params = [bias, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = len(yy)

            # Forward
            # Linear part
            linear = z @ w.T + bias  # (B, C)
            # Interaction part
            z2 = z * z  # (B, d)
            inter = np.zeros((B, C), np.float32)
            for f in range(K):
                Vf = V[:, :, f]  # (C, d)
                V2f = Vf * Vf
                ZV = z @ Vf.T    # (B, C)
                ZV2 = z2 @ V2f.T # (B, C)
                inter += 0.5 * (ZV * ZV - ZV2)
            scores = linear + inter  # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dS = (probs / B).astype(np.float32)  # (B, C)

            # Gradients
            dbias = dS.sum(axis=0)  # (C)
            dw = dS.T @ z + L2 * w  # (C, d)

            dV = np.zeros_like(V)
            for f in range(K):
                Vf = V[:, :, f]  # (C, d)
                ZV = z @ Vf.T    # (B, C)
                A = dS * ZV      # (B, C)
                dVf = A.T @ z - Vf * (dS.T @ z) + L2 * Vf
                dV[:, :, f] = dVf

            grads = [dbias, dw, dV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, k, C; mu[d], sd[d], bias[C], w[C][d], V[C][d][k]
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (rank-k) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + C + (long)C * d + (long)C * d * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *bias = sd + d;
    const float *w = bias + C;
    const float *V = w + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *z2 = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            float val = (float)xi[j];
            z[j] = (val - mu[j]) / sd[j];
            z2[j] = z[j] * z[j];
        }

        for (int c = 0; c < C; c++) {
            float s = bias[c];
            const float *wc = w + (long)c * d;
            for (int j = 0; j < d; j++) s += wc[j] * z[j];

            for (int f = 0; f < K; f++) {
                const float *Vcf = V + ((long)c * d + (long)f * C * d);
                float sum_vz = 0.0f, sum_v2z2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = Vcf[j];
                    sum_vz += v * z[j];
                    sum_v2z2 += v * v * z2[j];
                }
                s += 0.5f * (sum_vz * sum_vz - sum_v2z2);
            }
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```