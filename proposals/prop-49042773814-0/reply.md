```hypothesis
Family: label-fm2 (Factorization Machine degree-2 with rank-4 factors per class).
Why: Captures all pairwise pixel interactions (critical for digit strokes) with only O(C*K*d) params (≈3200), enabling strong non-linear accuracy at linear-model inference cost (~3000 Ir/item). The ordinal z-scored features match the data structure.
Failure mode: If rank-4 is insufficient for complex interactions, or Adam converges poorly on the non-convex FM loss, accuracy may stall near linear baseline (0.96).
```

```python
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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

    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    Z = ((X - mu) / sigma).astype(np.float32)

    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (C, d)) * math.sqrt(2.0 / d)).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, K, d)) * math.sqrt(2.0 / (K * d))).astype(np.float32)

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = len(Z)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]
            b = len(yy)

            Vz = np.einsum('ckd,bd->cbk', V, z)
            sum_sq = np.sum(Vz * Vz, axis=2)
            norm2 = np.sum(V * V, axis=1)
            sum_sq_col = np.einsum('cd,bd->cb', norm2, z * z)
            interaction = 0.5 * (sum_sq - sum_sq_col)
            linear = w0[:, None] + w @ z.T
            scores = linear + interaction

            scores -= scores.max(axis=0, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=0, keepdims=True)
            probs[yy, np.arange(b)] -= 1.0
            grad_scores = probs / b

            grad_w0 = grad_scores.sum(axis=1) + L2 * w0
            grad_w = grad_scores @ z + L2 * w

            grad_V = np.zeros_like(V)
            for k in range(K):
                Vz_k = Vz[:, :, k]
                V_k = V[:, k, :]
                diff = Vz_k[:, :, None] - z[None, :, :] * V_k[:, None, :]
                grad_V[:, k, :] = np.einsum('cbd,cbd->cd', grad_scores[:, :, None] * z[None, :, :], diff) + L2 * V_k

            grads = [grad_w0, grad_w, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    norm2 = np.sum(V * V, axis=1).astype(np.float32)

    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += norm2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L * (2L * d + (long)C * (1 + d + (long)K * d + d));
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mu = ptr; ptr += d;
    float *sigma = ptr; ptr += d;
    float *w0 = ptr; ptr += C;
    float *w = ptr; ptr += (long)C * d;
    float *V = ptr; ptr += (long)C * K * d;
    float *norm2 = ptr; ptr += (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *Vz = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sigma[j];
        }

        for (int c = 0; c < C; c++) {
            float linear = w0[c];
            for (int j = 0; j < d; j++) {
                linear += w[(long)c * d + j] * z[j];
            }

            for (int f = 0; f < K; f++) Vz[f] = 0.0f;
            for (int j = 0; j < d; j++) {
                float zj = z[j];
                if (zj == 0.0f) continue;
                for (int f = 0; f < K; f++) {
                    Vz[f] += V[((long)c * K + f) * d + j] * zj;
                }
            }
            float sum_sq = 0.0f;
            for (int f = 0; f < K; f++) sum_sq += Vz[f] * Vz[f];

            float sum_sq_col = 0.0f;
            for (int j = 0; j < d; j++) {
                float zj = z[j];
                sum_sq_col += zj * zj * norm2[(long)c * d + j];
            }

            float interaction = 0.5f * (sum_sq - sum_sq_col);
            scores[c] = linear + interaction;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```