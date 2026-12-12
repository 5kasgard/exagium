```hypothesis
Factorization Machine (FM) with latent dim 8 captures pairwise feature interactions (education×occupation, etc.) vital for tabular data while adding only O(d·k) inference cost. Fixed hyperparams: k=8, LR=1e-3, L2=1e-4, batch=64, ~24 epochs (SAMPLES=600k). If dev accuracy ≤0.8524 (label-linear), interactions aren't the main gap or rank 8 is insufficient.
```
```python
"""Factorization Machine for tabular label tasks: 2nd-order interactions via low-rank embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Format: int32 magic=0x464D3130, d, k, C; float32 w0[C]; float32 W_lin[d*256*C]; float32 V[d*256*C*k]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    w0 = np.zeros(C, np.float32)
    W_lin = np.zeros((d, 256, C), np.float32)
    V = (rng.uniform(-1, 1, (d, 256, C, K)) * math.sqrt(6.0 / (1 + K))).astype(np.float32)

    params = [w0, W_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            b = xb.shape[0]

            scores = np.tile(w0, (b, 1))
            v_sum = np.zeros((b, C, K), np.float32)
            v_sq_sum = np.zeros((b, C, K), np.float32)

            for j in range(d):
                v = xb[:, j]
                scores += W_lin[j, v]
                v_j = V[j, v]
                v_sum += v_j
                v_sq_sum += v_j * v_j

            interaction = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=2)
            scores += interaction

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad_scores = probs / b

            grad_w0 = grad_scores.sum(axis=0)
            grad_W_lin = np.zeros_like(W_lin)
            grad_V = np.zeros_like(V)

            for j in range(d):
                v = xb[:, j]
                np.add.at(grad_W_lin[j], v, grad_scores)
                diff = v_sum - V[j, v]
                grad_V_j = diff * grad_scores[:, :, np.newaxis]
                np.add.at(grad_V[j], v, grad_V_j)

            grad_W_lin += L2 * W_lin
            grad_V += L2 * V

            t += 1
            grads = [grad_w0, grad_W_lin, grad_V]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_ = state[i]
                m *= 0.9; m += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * C + 4L * d * 256 * C + 4L * d * 256 * C * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *W_lin = w0 + C;
    const float *V = W_lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * C * K);
    float *v_sq_sum = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            for (int u = 0; u < K; u++) {
                v_sum[c * K + u] = 0.0f;
                v_sq_sum[c * K + u] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *W_ptr = W_lin + ((long)j * 256 + v) * C;
            const float *V_ptr = V + ((long)j * 256 + v) * C * K;
            for (int c = 0; c < C; c++) {
                scores[c] += W_ptr[c];
                for (int u = 0; u < K; u++) {
                    float val = V_ptr[c * K + u];
                    v_sum[c * K + u] += val;
                    v_sq_sum[c * K + u] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                float s = v_sum[c * K + u];
                inter += s * s - v_sq_sum[c * K + u];
            }
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```