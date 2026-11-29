```hypothesis
Factorization Machine (degree-2) with small embedding dimension (k=4) per class.
Captures pairwise feature interactions (e.g., education×occupation) that linear models miss,
while inference stays O(d·C·k) ~ 100 FLOPs/item – only ~2× label-linear cost.
If dev accuracy ≤ 0.8524 or Ir/item > 1500, the family does not justify its complexity.
```
```python
"""Factorization Machine (degree-2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x464D3130, int32 d,k,C; float32 lin[d][256][C], emb[d][256][C][k], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K = 4  # embedding dimension (tunable; fixed here)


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: linear[d,256,C], emb[d,256,C,K], bias[C]
    lin = np.zeros((d, 256, C), np.float32)
    emb = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [lin, emb, bias]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward
            logits = np.zeros((B, C), np.float32)
            emb_sum = np.zeros((B, C, K), np.float32)
            emb_sum_sq = np.zeros((B, C, K), np.float32)

            for c in range(C):
                logits[:, c] = bias[c]
                for j in range(d):
                    vals = xb[:, j]
                    logits[:, c] += lin[j, vals, c]
                    ev = emb[j, vals, c, :]  # (B, K)
                    emb_sum[:, c, :] += ev
                    emb_sum_sq[:, c, :] += ev * ev

            for c in range(C):
                fm = 0.5 * np.sum(emb_sum[:, c, :] ** 2 - emb_sum_sq[:, c, :], axis=1)
                logits[:, c] += fm

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B  # (B, C)

            # Gradients
            lin_g = np.zeros_like(lin)
            emb_g = np.zeros_like(emb)
            bias_g = np.zeros_like(bias)

            for c in range(C):
                pc = probs[:, c]  # (B,)
                bias_g[c] = pc.sum()
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(lin_g[j, :, c], vals, pc)
                    # d/dv = (sum_v - v) * pc
                    ev = emb[j, vals, c, :]  # (B, K)
                    grad_emb = (emb_sum[:, c, :] - ev) * pc[:, None]
                    np.add.at(emb_g[j, :, c, :], vals, grad_emb)

            # L2
            lin_g += L2 * lin
            emb_g += L2 * emb

            grads = [lin_g, emb_g, bias_g]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<4i", magic, d, K, C)
    body = lin.astype("<f4").tobytes() + emb.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree-2) inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights: magic 0x464D3130, int32 d,k,C; float32 lin[d][256][C], emb[d][256][C][k], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *emb = lin + (long)d * 256 * C;
    const float *bias = emb + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *emb_sum = malloc(sizeof(float) * C * K);
    float *emb_sum_sq = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int f = 0; f < K; f++) {
                emb_sum[c * K + f] = 0.0f;
                emb_sum_sq[c * K + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) {
                scores[c] += lin[base + c];
                long emb_base = (base * K) + c * K;
                for (int f = 0; f < K; f++) {
                    float ev = emb[emb_base + f];
                    emb_sum[c * K + f] += ev;
                    emb_sum_sq[c * K + f] += ev * ev;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = emb_sum[c * K + f];
                fm += 0.5f * (s * s - emb_sum_sq[c * K + f]);
            }
            scores[c] += fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```