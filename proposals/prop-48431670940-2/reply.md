```hypothesis
Family: label-fm (Factorization Machine with per-byte embeddings). The Adult dataset has strong pairwise interactions (e.g., education×occupation, marital-status×sex) that linear models miss. A low-rank FM (K=4) adds ~14k parameters over label-linear, capturing these interactions with O(d·K) inference cost. Trained with the same Adam schedule on the full 26k rows, it should exceed 0.8524 accuracy. Failure: dev accuracy ≤ 0.8524 or inference cost > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

# hyper-parameters (fixed; could be tuned on last 20% of train.in)
K = 4                     # FM latent dimension
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D0001        # 'FM' + version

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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters: linear[d,256,C], V[d,256,K], bias[C], w_inter[C]
    linear = np.zeros((d, 256, C), np.float32)
    V = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    w_inter = np.zeros(C, np.float32)
    params = [linear, V, bias, w_inter]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin = bias + np.sum(linear[xb, np.arange(d)], axis=1)                 # (bsz, C)
            S = np.sum(V[xb, np.arange(d)], axis=1)                               # (bsz, K)
            S2 = np.sum(V[xb, np.arange(d)] ** 2, axis=1)                         # (bsz, K)
            inter = 0.5 * np.sum(S * S - S2, axis=1, keepdims=True)               # (bsz, 1)
            logits = lin + w_inter * inter                                        # (bsz, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = probs / bsz                                             # (bsz, C)

            # gradients
            grad_linear = np.zeros_like(linear)
            grad_V = np.zeros_like(V)
            grad_bias = grad_logits.sum(axis=0)
            grad_w_inter = np.sum(grad_logits * inter, axis=0)

            # scatter-add for linear and V
            for j in range(d):
                vals = xb[:, j]
                np.add.at(grad_linear[j], vals, grad_logits)
                gV = (grad_logits @ w_inter[None, :])[:, None] * (S[:, None, :] - V[j, vals, :])  # (bsz, K)
                np.add.at(grad_V[j], vals, gV)

            # L2 regularization
            grad_linear += L2 * linear
            grad_V += L2 * V
            grad_bias += L2 * bias
            grad_w_inter += L2 * w_inter

            grads = [grad_linear, grad_V, grad_bias, grad_w_inter]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += w_inter.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N */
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
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *V = linear + (long)d * 256 * C;
    const float *bias = V + (long)d * 256 * K;
    const float *w_inter = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int kk = 0; kk < K; kk++) S[kk] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_j = linear + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) logits[c] += lin_j[c];
            const float *V_j = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) S[kk] += V_j[kk];
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += S[kk] * S[kk];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *V_j = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) inter -= V_j[kk] * V_j[kk];
        }
        inter *= 0.5f;

        for (int c = 0; c < C; c++) logits[c] += w_inter[c] * inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```