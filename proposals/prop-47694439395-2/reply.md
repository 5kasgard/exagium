```hypothesis
Factorization Machine (label-fm) captures pairwise feature interactions (e.g., education×occupation) crucial for Adult dataset, beating linear models. Uses per-feature-value latent vectors (k=8) shared across classes with class-specific linear terms. Trained with Adam (lr=1e-2, L2=1e-4). If dev accuracy ≤ 0.8524 (label-linear), interactions aren't helping or k=8 is insufficient.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Learns per-feature-value linear weights and k-dim latent vectors per class.
Adam lr=1e-2, L2=1e-4, minibatch 256, epochs min(50, ceil(300000/n)).
Exports: int32 magic 0x464D3130, d, C, k; float32 bias[C], linear[d][256][C], latent[d][256][C][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50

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

    # Parameters
    bias = np.zeros(C, np.float32)
    linear = np.zeros((d, 256, C), np.float32)
    latent = (rng.normal(0, 0.01, (d, 256, C, K))).astype(np.float32)

    params = [bias, linear, latent]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            scores = np.zeros((B, C), np.float32)
            scores += bias[None, :]
            for j in range(d):
                scores += linear[j, xb[:, j], :]
            for c in range(C):
                for j1 in range(d):
                    v1 = latent[j1, xb[:, j1], c, :]
                    for j2 in range(j1 + 1, d):
                        v2 = latent[j2, xb[:, j2], c, :]
                        scores[:, c] += np.sum(v1 * v2, axis=1)

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            grad_bias = probs.sum(axis=0)
            grad_linear = np.zeros_like(linear)
            grad_latent = np.zeros_like(latent)

            for c in range(C):
                pc = probs[:, c]
                for j in range(d):
                    np.add.at(grad_linear[j, :, c], xb[:, j], pc)
                V_batch = np.stack([latent[j, xb[:, j], c, :] for j in range(d)], axis=1)
                total_V = V_batch.sum(axis=1)
                for j in range(d):
                    context = total_V - V_batch[:, j, :]
                    np.add.at(grad_latent[j, :, c, :], xb[:, j], pc[:, None] * context)

            grad_linear += L2 * linear
            grad_latent += L2 * latent

            grads = [grad_bias, grad_linear, grad_latent]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, C, K)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad header\n"); return 3;
    }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *latent = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *lin = linear + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lin[c];
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            const float *vec[14];
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                vec[j] = latent + ((((long)j * 256 + v) * C + c) * K);
            }
            for (int j1 = 0; j1 < d; j1++) {
                const float *v1 = vec[j1];
                for (int j2 = j1 + 1; j2 < d; j2++) {
                    const float *v2 = vec[j2];
                    for (int f = 0; f < K; f++) inter += v1[f] * v2[f];
                }
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```