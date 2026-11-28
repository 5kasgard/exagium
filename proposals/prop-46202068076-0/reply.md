```hypothesis
Family: label-fm (Factorization Machine with k=8 latent factors per class).
Why: Adult income has strong pairwise interactions (education×occupation, marital×sex, hours×age) that linear models miss. The data already provides 256-bin quantized features per column, so we can learn a 256×k embedding per field directly—no one-hot expansion needed. With k=8 and C=2, params ≈ 65K (vs linear’s ~7K), inference ~400 FLOP/item (vs linear’s ~30), still tiny. FM captures all 91 field pairs via low-rank dot products.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear), meaning interactions don’t help or SGD doesn’t converge.
```
```python
"""Factorization Machine for tabular label tasks with 256-bin byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format: magic=0x464D3130 ('FM10'), int32 d, C, k; float32 W[C][d][256], V[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 200000, 50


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

    # Parameters: W[c, f, v] linear, V[c, f, v, k] embeddings
    W = np.zeros((C, d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, max(10, math.ceil(SAMPLES / n)))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d) uint8
            yb = y[idx]          # (b,) int64
            b = xb.shape[0]

            # Forward: scores[c, i] = linear + FM interaction
            # Linear part: sum_f W[c, f, xb[i,f]]
            lin = np.zeros((C, b), dtype=np.float32)
            for c in range(C):
                for f in range(d):
                    lin[c] += W[c, f, xb[:, f]]

            # FM interaction: 0.5 * sum_k ( (sum_f V[c,f,xb,i,k])^2 - sum_f V[c,f,xb,i,k]^2 )
            inter = np.zeros((C, b), dtype=np.float32)
            for c in range(C):
                sum_v = np.zeros((b, K), dtype=np.float32)
                sum_v2 = np.zeros((b, K), dtype=np.float32)
                for f in range(d):
                    vf = V[c, f, xb[:, f]]          # (b, K)
                    sum_v += vf
                    sum_v2 += vf * vf
                inter[c] = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            scores = lin + inter                     # (C, b)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=0, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=0, keepdims=True)   # (C, b)
            probs[yb, np.arange(b)] -= 1.0
            grad_scores = probs.astype(np.float32) / b                    # (C, b)

            # Gradients
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)

            # Linear gradients: gW[c, f, v] += sum_{i: xb[i,f]==v} grad_scores[c,i]
            for c in range(C):
                for f in range(d):
                    np.add.at(gW[c, f], xb[:, f], grad_scores[c])

            # FM gradients
            for c in range(C):
                # For each feature f, we need sum_{f'!=f} V[c, f', xb, :]  = sum_v - V[c,f,xb,:]
                for f in range(d):
                    vf = V[c, f, xb[:, f]]          # (b, K)
                    # interaction term derivative w.r.t vf is (sum_v - vf) * grad_scores[c,:,None]
                    # because d/d vf [0.5*(sum_v^2 - sum_v2)] = sum_v - vf
                    sum_v = np.zeros((b, K), dtype=np.float32)
                    for fp in range(d):
                        sum_v += V[c, fp, xb[:, fp]]
                    gv = (sum_v - vf) * grad_scores[c][:, None]    # (b, K)
                    np.add.at(gV[c, f], xb[:, f], gv)

            # L2 regularization
            gW += L2 * W
            gV += L2 * V

            # Adam update
            t += 1
            lr_t = LR * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)

            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            W -= lr_t * mW / (np.sqrt(vW) + eps)

            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * gV * gV
            V -= lr_t * mV / (np.sqrt(vV) + eps)

    # Pack weights: magic, d, C, K, then W (C*d*256), then V (C*d*256*K)
    magic = 0x464D3130  # 'FM10'
    header = struct.pack("<4i", magic, d, C, K)
    out = header + W.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (0..255 per field). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 14 || C != 2 || K != 8) { fprintf(stderr, "unexpected dims: d=%d C=%d K=%d\n", d, C, K); return 3; }
    size_t expected = 16 + 4L * C * d * 256 * (1 + K);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            // Linear part
            float lin = 0.0f;
            for (int f = 0; f < d; f++) lin += W[((long)c * d + f) * 256 + xi[f]];

            // FM interaction
            for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }
            for (int f = 0; f < d; f++) {
                const float *vf = V + (((long)c * d + f) * 256 + xi[f]) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = vf[kk];
                    sum_v[kk] += val;
                    sum_v2[kk] += val * val;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += sum_v[kk] * sum_v[kk] - sum_v2[kk];
            inter *= 0.5f;

            scores[c] = lin + inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```