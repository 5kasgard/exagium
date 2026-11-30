```hypothesis
Family: label-fm (Factorization Machine with shared embeddings). Captures pairwise interactions between the 16 context positions via a low-rank (k=8) shared embedding space, adding only ~35K interaction params to the linear baseline. Expect >0.35 dev accuracy at ~15k Ir/item. Fails if accuracy ≤ label-linear (0.3375) or cost >20k Ir/item.
```
```python
"""Factorization Machine with shared embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Weights: magic 0x464D4C31, int32 d,k,C; float32 V[d][256][k], W_lin[d][256][C], b[C], W_fm[C][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 128, 600000, 20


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

    # params
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)      # shared embeddings
    W_lin = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)  # linear weights
    b = np.zeros(C, np.float32)                                     # bias
    W_fm = (rng.normal(0, 0.01, (C, K))).astype(np.float32)        # FM weights per class

    params = [V, W_lin, b, W_fm]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # forward
            # V part: sum_f, sum_sq_f per factor
            sum_f = np.zeros((bs, K), np.float32)
            sum_sq_f = np.zeros((bs, K), np.float32)
            for j in range(d):
                v = V[j, xb[:, j]]          # (bs, K)
                sum_f += v
                sum_sq_f += v * v
            fm_val = 0.5 * (sum_f * sum_f - sum_sq_f)               # (bs, K)

            # linear part
            lin = np.zeros((bs, C), np.float32)
            for j in range(d):
                lin += W_lin[j, xb[:, j]]                           # (bs, C)
            lin += b

            # FM contribution per class
            fm_contrib = fm_val @ W_fm.T                            # (bs, C)

            logits = lin + fm_contrib                               # (bs, C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)           # (bs, C)

            # gradients
            grad_W_lin = np.zeros_like(W_lin)
            grad_V = np.zeros_like(V)
            grad_b = grad_logits.sum(axis=0).astype(np.float32)
            grad_W_fm = np.zeros_like(W_fm)

            # grad_W_fm: (bs, K)^T @ (bs, C) -> (K, C) -> transpose
            grad_W_fm = fm_val.T @ grad_logits                      # (K, C)
            grad_W_fm = grad_W_fm.T                                 # (C, K)

            # grad for linear part: for each j, scatter-add grad_logits to W_lin[j, xb[:, j]]
            for j in range(d):
                np.add.at(grad_W_lin[j], xb[:, j], grad_logits)

            # grad for V: need grad_fm_val = grad_logits @ W_fm  (bs, K)
            grad_fm_val = grad_logits @ W_fm                        # (bs, K)
            # fm_val = 0.5*(sum_f^2 - sum_sq_f)
            # d fm_val / d v = sum_f - v   (per factor, per example)
            for j in range(d):
                v = V[j, xb[:, j]]                                  # (bs, K)
                grad_v = grad_fm_val * (sum_f - v)                  # (bs, K)
                np.add.at(grad_V[j], xb[:, j], grad_v)

            # L2 regularization
            grad_V += L2 * V
            grad_W_lin += L2 * W_lin
            grad_W_fm += L2 * W_fm
            # no L2 on bias

            grads = [grad_V, grad_W_lin, grad_b, grad_W_fm]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += V.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W_fm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine with shared embeddings: ./infer weights.bin in.rec N
 * Input: 16 bytes. Output: 1 byte class index (0..64). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16L
        + 4L * d * 256 * K         // V
        + 4L * d * 256 * C         // W_lin
        + 4L * C                   // b
        + 4L * C * K;              // W_fm
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *V = p; p += d * 256 * K;
    const float *W_lin = p; p += d * 256 * C;
    const float *b = p; p += C;
    const float *W_fm = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *sum_f = malloc(sizeof(float) * K);
    float *sum_sq_f = malloc(sizeof(float) * K);
    float *fm_val = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // reset accumulators
        for (int f = 0; f < K; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        // accumulate V
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float val = v[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }

        // fm_val = 0.5*(sum_f^2 - sum_sq_f)
        for (int f = 0; f < K; f++) {
            fm_val[f] = 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        }

        // linear part + bias
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = W_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        // FM contribution per class
        for (int c = 0; c < C; c++) {
            const float *wf = W_fm + (long)c * K;
            float acc = 0.0f;
            for (int f = 0; f < K; f++) acc += fm_val[f] * wf[f];
            scores[c] += acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_f); free(sum_sq_f); free(fm_val); free(scores);
    return 0;
}
```