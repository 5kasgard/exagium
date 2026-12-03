```hypothesis
Family: label-poly2 (quadratic polynomial on z-scored pixels).
Why: Optdigits pixels are ordinal 0..16; linear models ignore stroke curvature captured by pairwise products. A degree-2 polynomial adds all 2080 pairwise terms (plus 64 linear) and stays tiny (≈86 KB weights). It should beat label-linear (0.9613) and approach label-mlp16 (0.9770) with lower inference cost (no hidden layer, just one fused multiply-add loop).
Failure signal: dev accuracy ≤ 0.965 (does not justify the extra parameters over label-linear).
```

```python
"""label-poly2: quadratic polynomial on z-scored ordinal pixels.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Exports: magic 0x504F4C32, d, num_features, C; float32 mean[d], inv_std[d], bias[C], weights[C*num_features] (class-major)."""
import json, math, struct, sys

import numpy as np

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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # z-score per pixel (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = ((X - mu) * inv_sd).astype(np.float32)  # n x d

    # Expand to quadratic features: linear (d) + pairwise i<=j (d*(d+1)/2)
    num_lin = d
    num_quad = d * (d + 1) // 2
    num_feat = num_lin + num_quad
    Z_exp = np.empty((n, num_feat), dtype=np.float32)
    Z_exp[:, :num_lin] = Z
    col = num_lin
    for i in range(d):
        for j in range(i, d):
            Z_exp[:, col] = Z[:, i] * Z[:, j]
            col += 1

    # Initialize weights and bias
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (num_feat, C)) * math.sqrt(6.0 / num_feat)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_exp[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)  # batch x C
            # Gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, num_feat, C; mean[d], inv_sd[d], bias[C], weights[C*num_feat] (class-major)
    magic = 0x504F4C32  # 'POL2'
    header = struct.pack("<4i", magic, d, num_feat, C)
    mean_bytes = mu.astype("<f4").tobytes()
    inv_sd_bytes = inv_sd.astype("<f4").tobytes()
    bias_bytes = b.astype("<f4").tobytes()
    # Transpose W to class-major (C x num_feat)
    W_cm = W.T.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + mean_bytes + inv_sd_bytes + bias_bytes + W_cm)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format: int32 magic(0x504F4C32), d, num_feat, C;
 * float32 mean[d], inv_std[d], bias[C], weights[C*num_feat] (class-major). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], num_feat = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * d + 4L * d + 4L * C + 4L * C * num_feat;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *bias = inv_std + d;
    const float *weights = bias + C;  // class-major: [C][num_feat]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) * inv_std[j];

        // Linear part + bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            for (int c = 0; c < C; c++) scores[c] += weights[c * num_feat + j] * zj;
        }

        // Quadratic part (i<=j)
        int feat_idx = d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                float prod = z[i1] * z[i2];
                for (int c = 0; c < C; c++) scores[c] += weights[c * num_feat + feat_idx] * prod;
                feat_idx++;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```