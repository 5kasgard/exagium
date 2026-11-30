```hypothesis
Propose "label-fm": a Factorization Machine with latent dimension k=8. FMs model pairwise feature interactions via low-rank decomposition, capturing pixel correlations crucial for digit recognition. The O(d*k) inference trick (using sum_vx^2 - sum_vx2) keeps CPU cost near linear models. On optdigits, this should exceed label-linear's 0.9613 accuracy by modeling stroke interactions, while staying faster than label-mlp16. Failure if dev accuracy <0.96 or instructions/item >2x label-linear.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 norm[d][256]; per class: w0, w[d], V[d][k]."""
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

    # normalization per feature (ordinal -> z-score)
    norm = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        norm[j] = ((np.arange(256) - mu) / sd).astype(np.float32)

    Xn = norm[np.arange(d), X.T].T  # (n, d)

    # parameters per class
    w0 = np.zeros(C, np.float32)
    w = (rng.uniform(-1, 1, (C, d)) * math.sqrt(6.0 / d)).astype(np.float32)
    V = (rng.uniform(-1, 1, (C, d, K)) * math.sqrt(6.0 / d)).astype(np.float32)

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (B, d)
            yb = y[idx]           # (B,)

            # forward
            linear = xb @ w.T + w0  # (B, C)
            for f in range(K):
                a = xb @ V[:, :, f].T          # (B, C)
                b = (xb**2) @ (V[:, :, f]**2).T # (B, C)
                linear += 0.5 * (a*a - b)

            # softmax + cross-entropy gradient
            maxv = linear.max(axis=1, keepdims=True)
            exp = np.exp(linear - maxv)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_s = (probs / len(yb)).astype(np.float32)  # (B, C)

            # gradients
            gw0 = grad_s.sum(axis=0) + L2 * w0
            gw = grad_s.T @ xb + L2 * w
            gV = np.zeros_like(V)
            for c in range(C):
                for f in range(K):
                    a_cf = xb @ V[c, :, f]          # (B,)
                    # dL/dV_cif = sum_b grad_s[b,c] * xb[b,i] * (a_cf[b] - V[c,i,f] * xb[b,i])
                    term1 = (grad_s[:, c][:, None] * a_cf[:, None]) * xb      # (B, d)
                    term2 = (grad_s[:, c][:, None] * xb**2) * V[c, :, f]      # (B, d)
                    gV[c, :, f] = (term1 - term2).sum(axis=0) + L2 * V[c, :, f]

            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += norm.astype("<f4").tobytes()
    for c in range(C):
        out += np.array([w0[c]], dtype="<f4").tobytes()
        out += w[c].astype("<f4").tobytes()
        out += V[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *norm = (const float *)(hd + 4);
    size_t norm_sz = (size_t)d * 256;
    const float *cls = norm + norm_sz;
    size_t per_cls = 1 + d + (size_t)d * K;
    size_t expect = 16 + norm_sz * 4 + (size_t)C * per_cls * 4;
    if (nw != (long)expect) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_vx = malloc(sizeof(float) * C * K);
    float *sum_vx2 = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // fetch normalized features
        float xn[256];  // d <= 256 in practice
        for (int j = 0; j < d; j++) xn[j] = norm[j * 256 + xi[j]];

        for (int c = 0; c < C; c++) {
            const float *w0 = cls + c * per_cls;
            const float *w = w0 + 1;
            const float *V = w + d;
            scores[c] = w0[0];
            for (int j = 0; j < d; j++) scores[c] += w[j] * xn[j];
            for (int f = 0; f < K; f++) {
                sum_vx[c * K + f] = 0.0f;
                sum_vx2[c * K + f] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                for (int f = 0; f < K; f++) {
                    float v = V[(size_t)j * K + f];
                    float vx = v * xn[j];
                    sum_vx[c * K + f] += vx;
                    sum_vx2[c * K + f] += vx * vx;
                }
            }
            for (int f = 0; f < K; f++) {
                float s = sum_vx[c * K + f];
                scores[c] += 0.5f * (s * s - sum_vx2[c * K + f]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```