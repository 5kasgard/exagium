```hypothesis
Factorization Machine (label-fm) with k=8 shared embeddings captures pairwise feature interactions that the linear model misses, crucial for Adult's mixed ordinal/categorical features. Direct per-byte parameterization avoids encoding overhead. Expects dev accuracy >0.855 at ~1000 Ir/item. Fails if accuracy ≤0.8524 or Ir/item >2000.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Learns per-byte linear weights + k-dim embeddings.
Logits = bias + sum_j linear_w[j, x_j] + (sum_j embed[j, x_j]) @ W_out.  Adam, L2, minibatch 64."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 300000, 50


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

    # params: linear_w[d,256,C], embed[d,256,K], W_out[K,C], bias[C]
    linear_w = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    W_out = (rng.normal(0, 0.01, (K, C))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [linear_w, embed, W_out, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            h = np.zeros((bsz, K), np.float32)
            logits = np.broadcast_to(bias, (bsz, C)).copy()
            for j in range(d):
                v = xb[:, j]
                logits += linear_w[j, v]
                h += embed[j, v]
            logits += h @ W_out

            # softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            g = probs / bsz  # (bsz, C)

            # gradients
            g_linear = np.zeros_like(linear_w)
            g_embed = np.zeros_like(embed)
            g_Wout = np.zeros_like(W_out)
            g_bias = g.sum(axis=0).astype(np.float32)

            for j in range(d):
                v = xb[:, j]
                np.add.at(g_linear[j], v, g)
                # g_embed[j, v, u] += sum_c g[:,c] * W_out[u,c]
                gu = g @ W_out.T  # (bsz, K)
                np.add.at(g_embed[j], v, gu)

            g_Wout = h.T @ g  # (K, C)

            grads = [g_linear, g_embed, g_Wout, g_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # export: magic, d, K, C, then flat arrays in order
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += linear_w.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 256 * C * 4
        + (size_t)d * 256 * K * 4
        + (size_t)K * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *linear_w = p; p += (size_t)d * 256 * C;
    const float *embed = p; p += (size_t)d * 256 * K;
    const float *W_out = p; p += (size_t)K * C;
    const float *bias = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(K, sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];
        memset(h, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lw = linear_w + ((size_t)j * 256 + v) * C;
            const float *em = embed + ((size_t)j * 256 + v) * K;
            for (int c = 0; c < C; c++) logits[c] += lw[c];
            for (int u = 0; u < K; u++) h[u] += em[u];
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int u = 0; u < K; u++) sum += h[u] * W_out[u * C + c];
            logits[c] += sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```