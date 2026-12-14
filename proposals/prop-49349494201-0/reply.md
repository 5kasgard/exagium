```hypothesis
Family: label-poly2local — quadratic classifier with 4-connected neighbor interactions on the 8×8 grid.
Why: Optdigits pixels have strong local spatial correlation; a linear model misses pairwise stroke continuity.
Adding 112 local products (zᵢzⱼ for horizontal/vertical neighbors) to the 64 linear z-scored features gives 176
features — still tiny, trainable with the same deterministic Adam routine, and inference is ~300 FLOPs/item.
Expected: >0.970 dev accuracy at <6000 Ir/item (beats label-linear 0.9613/5059, cheaper than label-mlp16 0.9770/8686).
Failure signal: dev accuracy ≤0.965 or Ir/item >8000.
```
```python
"""label-poly2local: quadratic classifier with 4-connected neighbor interactions on 8x8 grid.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x504F4C32, d=64, P=112, C=10; float32 mu[64], inv_sd[64], W_lin[64][10], W_pair[112][10], bias[10]."""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64, "label-poly2local expects 64-byte input (8x8)"

    rng = np.random.default_rng(SEED)

    # z-score per pixel
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z_lin = ((X - mu) * inv_sd).astype(np.float32)  # n x 64

    # 4-connected neighbor pairs on 8x8: horizontal (56) + vertical (56) = 112
    pairs = []
    for r in range(8):
        for c in range(7):
            pairs.append((r * 8 + c, r * 8 + c + 1))
    for r in range(7):
        for c in range(8):
            pairs.append((r * 8 + c, (r + 1) * 8 + c))
    P = len(pairs)
    assert P == 112

    Z_pair = np.empty((n, P), dtype=np.float32)
    for p, (i, j) in enumerate(pairs):
        Z_pair[:, p] = Z_lin[:, i] * Z_lin[:, j]

    Z = np.concatenate([Z_lin, Z_pair], axis=1)  # n x 176
    k = Z.shape[1]

    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + bias
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)  # n x C
            grad_W = z.T @ grad + L2 * W
            grad_bias = grad.sum(axis=0)
            grads = [grad_W, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Split weights back
    W_lin = W[:64]
    W_pair = W[64:]

    # Pack weights.bin
    # magic, d, P, C
    out = struct.pack("<4i", 0x504F4C32, 64, 112, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += W_pair.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2local inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels 0..16). Output: 1-byte class 0..9.
 * Weights format: magic 0x504F4C32, int32 d=64, P=112, C=10;
 * float32 mu[64], inv_sd[64], W_lin[64][10], W_pair[112][10], bias[10]. */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || P != 112 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * (64 * 2 + 64 * C + P * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *inv_sd = mu + 64;
    const float *W_lin = inv_sd + 64;
    const float *W_pair = W_lin + 64 * C;
    const float *bias = W_pair + P * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float score[10];

    // 4-connected neighbor pairs (same order as train.py)
    int pairs[112][2];
    int pidx = 0;
    for (int r = 0; r < 8; r++)
        for (int c = 0; c < 7; c++)
            { pairs[pidx][0] = r * 8 + c; pairs[pidx][1] = r * 8 + c + 1; pidx++; }
    for (int r = 0; r < 7; r++)
        for (int c = 0; c < 8; c++)
            { pairs[pidx][0] = r * 8 + c; pairs[pidx][1] = (r + 1) * 8 + c; pidx++; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // z-score
        for (int j = 0; j < 64; j++)
            z[j] = (xi[j] - mu[j]) * inv_sd[j];

        // linear + bias
        for (int c = 0; c < 10; c++) score[c] = bias[c];
        for (int j = 0; j < 64; j++) {
            float zj = z[j];
            const float *w = W_lin + j * 10;
            for (int c = 0; c < 10; c++) score[c] += zj * w[c];
        }
        // pairwise
        for (int p = 0; p < 112; p++) {
            float zp = z[pairs[p][0]] * z[pairs[p][1]];
            const float *w = W_pair + p * 10;
            for (int c = 0; c < 10; c++) score[c] += zp * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```