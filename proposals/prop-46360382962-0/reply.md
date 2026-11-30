```hypothesis
Family: label-fm (Factorization Machine, degree 2, rank 4). 
Why: Adult has 14 mixed-type features; pairwise interactions capture non-linearities that linear models miss, while a low-rank factorization keeps parameters small (~72 KiB) and inference fast (O(d·k)). The label-mlp16 (0.8591) shows a hidden layer helps; FM gives similar expressivity with lower CPU cost. 
Failure signal: dev accuracy ≤ label-linear (0.8524) or Ir/item > 1000.
```

```python
"""Factorization Machine (degree 2, rank k) for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: each of the d=14 bytes is a categorical field with 256 possible values.
Model: bias + linear[field, value] + 0.5*( (sum_f v_{f,x_f})^2 - sum_f v_{f,x_f}^2 ).
Weights file: magic(0x464D3130), d, k, C(=1), linear[d*256], latent[d*256*k], bias.
"""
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Parameters: linear[d, 256], latent[d, 256, K], bias
    linear = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    latent = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    params = [linear, latent, bias[None]]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = xb.shape[0]

            # Forward
            lin_part = bias + np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)  # (m,)
            # latent sum per example: sum_f v_{f, x_f} -> (m, K)
            lat_sum = np.sum(latent[np.arange(d)[:, None], xb.T], axis=0)
            # interaction = 0.5 * (|lat_sum|^2 - sum_f |v_{f,x_f}|^2)
            sq_sum = np.sum(lat_sum * lat_sum, axis=1)
            sum_sq = np.sum(np.sum(latent[np.arange(d)[:, None], xb.T] ** 2, axis=2), axis=0)
            inter = 0.5 * (sq_sum - sum_sq)
            logit = lin_part + inter

            # Logistic loss gradient w.r.t logit
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32) / m

            # Gradients
            # bias
            g_bias = np.sum(grad_logit)
            # linear: for each field, value
            g_linear = np.zeros_like(linear)
            for f in range(d):
                vals = xb[:, f]
                np.add.at(g_linear[f], vals, grad_logit)
            g_linear += L2 * linear

            # latent: g_latent[f, v] = grad_logit * (lat_sum[:, f] - v)  summed over examples
            g_latent = np.zeros_like(latent)
            for f in range(d):
                vals = xb[:, f]
                # lat_sum[:, f] is the sum over fields of latent vectors for this example, but we need lat_sum minus v_f
                # For each example, the contribution to field f is grad_logit * (lat_sum - latent[f, val])
                diff = lat_sum - latent[f, vals]  # (m, K)
                for k in range(K):
                    np.add.at(g_latent[f, :, k], vals, grad_logit * diff[:, k])
            g_latent += L2 * latent

            grads = [g_linear, g_latent, np.array([g_bias], dtype=np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x464D3130, d, K, 1)
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2, rank k) inference.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d from weights). Output: 1 byte class (0/1). */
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
    if (C != 1 || d != 14 || K < 1 || K > 16) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *latent = linear + (long)d * 256;
    const float *bias = latent + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lat_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        for (int f = 0; f < d; f++) {
            uint8_t v = xi[f];
            logit += linear[(long)f * 256 + v];
        }

        for (int kk = 0; kk < K; kk++) lat_sum[kk] = 0.0f;
        for (int f = 0; f < d; f++) {
            uint8_t v = xi[f];
            const float *vf = latent + ((long)f * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) lat_sum[kk] += vf[kk];
        }

        float sq_sum = 0.0f, sum_sq = 0.0f;
        for (int f = 0; f < d; f++) {
            uint8_t v = xi[f];
            const float *vf = latent + ((long)f * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = vf[kk];
                sum_sq += val * val;
            }
        }
        for (int kk = 0; kk < K; kk++) sq_sum += lat_sum[kk] * lat_sum[kk];
        logit += 0.5f * (sq_sum - sum_sq);

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    free(lat_sum);
    return 0;
}
```