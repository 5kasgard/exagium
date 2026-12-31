```hypothesis
Family: label-fm (Factorization Machine, rank 4). 
Why: Adult income prediction benefits from pairwise feature interactions (e.g., education × occupation). FM captures these via low-rank latent vectors per (column, value, class), adding only O(d·K) inference work (d=14, K=4) over linear logistic regression. 
Failure: If dev accuracy ≤ 0.8524 (label-linear baseline), the interactions do not improve over main effects.
```

```python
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    L = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [L, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            linear = bias + np.sum(L[np.arange(d), xb.T, :], axis=0).T
            interaction = np.zeros((B, C), np.float32)
            sum_vx = np.zeros((B, C, K), np.float32)
            sum_v2x2 = np.zeros((B, C, K), np.float32)

            for c in range(C):
                for f in range(K):
                    svx = np.sum(V[np.arange(d), xb.T, c, f], axis=0)
                    sv2x2 = np.sum(V[np.arange(d), xb.T, c, f] ** 2, axis=0)
                    sum_vx[:, c, f] = svx
                    sum_v2x2[:, c, f] = sv2x2
                    interaction[:, c] += 0.5 * (svx ** 2 - sv2x2)

            scores = linear + interaction
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B

            grad_L = np.zeros_like(L)
            grad_V = np.zeros_like(V)
            grad_bias = grad_scores.sum(axis=0)

            for c in range(C):
                for j in range(d):
                    np.add.at(grad_L[j, :, c], xb[:, j], grad_scores[:, c])

            for c in range(C):
                for f in range(K):
                    svx = sum_vx[:, c, f]
                    for j in range(d):
                        v_vals = V[j, xb[:, j], c, f]
                        g = grad_scores[:, c] * (svx - v_vals)
                        np.add.at(grad_V[j, :, c, f], xb[:, j], g)

            grad_L += L2 * L
            grad_V += L2 * V
            grad_bias += L2 * bias

            grads = [grad_L, grad_V, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D0001, d, K, C)
    out += L.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C + (long)d * 256 * C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *L = (const float *)(hd + 4);
    const float *bias = L + (long)d * 256 * C;
    const float *V = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_vx = malloc(sizeof(float) * C * K);
    float *sum_v2x2 = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int f = 0; f < K; f++) {
                sum_vx[c * K + f] = 0.0f;
                sum_v2x2[c * K + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += L[((long)j * 256 + v) * C + c];
                for (int f = 0; f < K; f++) {
                    float val = V[(((long)j * 256 + v) * C + c) * K + f];
                    sum_vx[c * K + f] += val;
                    sum_v2x2[c * K + f] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                float svx = sum_vx[c * K + f];
                scores[c] += 0.5f * (svx * svx - sum_v2x2[c * K + f]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```