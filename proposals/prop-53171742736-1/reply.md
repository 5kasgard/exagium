```hypothesis
Family: label-fm (Factorization Machine). Captures pairwise pixel interactions via low-rank latent vectors (k=8), crucial for digit stroke patterns. O(C*k*d) inference (~5120 FMAs) beats GBDT speed while modeling feature crosses. Trained with Adam on softmax loss. Fails if interactions don't help or optimization diverges.
```
```python
import json, math, struct, sys
import numpy as np

MAGIC = 0x464D4C31
K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.1, 1e-4, 64, 300000, 100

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
    n = X.shape[0]

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = (1.0 / std).astype(np.float32)
    Z = ((X.astype(np.float32) - mean) * inv_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    scale = math.sqrt(6.0 / (d + K))
    w = (rng.uniform(-1, 1, (C, d)) * scale).astype(np.float32)
    V = (rng.uniform(-1, 1, (C, d, K)) * scale).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [w, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            m = len(yy)

            scores = z @ w.T + b
            for f in range(K):
                V_f = V[:, :, f]
                S = z @ V_f.T
                z2 = z * z
                V2 = V_f * V_f
                S2 = z2 @ V2.T
                scores += 0.5 * (S * S - S2)

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            g = (probs / m).astype(np.float32)

            grad_b = g.sum(axis=0)
            grad_w = g.T @ z + L2 * w

            grad_V = np.zeros_like(V)
            for f in range(K):
                V_f = V[:, :, f]
                S = z @ V_f.T
                term1 = (z.T @ (g * S)).T
                term2 = V_f * ((z * z).T @ g).T
                grad_V[:, :, f] = term1 - term2 + L2 * V_f

            grads = [grad_w, grad_V, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m1, v1 = state[i]
                m1 *= 0.9; m1 += 0.1 * gr
                v1 *= 0.999; v1 += 0.001 * gr * gr
                m_hat = m1 / (1 - 0.9 ** t)
                v_hat = v1 / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", MAGIC, d, C, K)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    long expected = 16L + 4L * (2L * d + (long)C * d + (long)C * d * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *w = inv_std + d;
    const float *V = w + (long)C * d;
    const float *b = V + (long)C * d * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * C);
    float *S2 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) * inv_std[j];

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *wc = w + (long)c * d;
            for (int j = 0; j < d; j++) sum += wc[j] * xnorm[j];
            scores[c] = sum;
        }

        for (int f = 0; f < K; f++) {
            for (int c = 0; c < C; c++) {
                S[c] = 0.0f; S2[c] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                float xj = xnorm[j];
                if (xj == 0.0f) continue;
                for (int c = 0; c < C; c++) {
                    float v = V[((long)c * d + j) * K + f];
                    float vx = v * xj;
                    S[c] += vx;
                    S2[c] += vx * vx;
                }
            }
            for (int c = 0; c < C; c++) {
                scores[c] += 0.5f * (S[c] * S[c] - S2[c]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```