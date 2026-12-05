```hypothesis
Family: label-fm (Factorization Machine). The Adult dataset has strong feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. A factorization machine with embedding dimension 8 captures all pairwise interactions in O(d·k) time (d=14, k=8) and adds only ~64k parameters. It should exceed label-linear's 0.8524 accuracy and approach label-mlp16's 0.8591 at lower inference cost (no hidden layer, just vector sums). Failure would be dev accuracy ≤0.8524 or instructions/item ≥ label-mlp16.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C; float32 embeddings[d][256][k][C], linear[d][256][C], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # embeddings: (d, 256, K, C)
    scale = math.sqrt(6.0 / (K + 1))
    emb = (rng.uniform(-1, 1, (d, 256, K, C)) * scale).astype(np.float32)
    lin = np.zeros((d, 256, C), np.float32)
    bias = np.zeros(C, np.float32)

    params = [emb, lin, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            logits = np.zeros((bsz, C), np.float32)
            for c in range(C):
                logits[:, c] = bias[c]
                for j in range(d):
                    v = xb[:, j]
                    logits[:, c] += lin[j, v, c]
                # interaction
                sum_vec = np.zeros((bsz, K), np.float32)
                sum_sq = np.zeros((bsz, K), np.float32)
                for j in range(d):
                    v = xb[:, j]
                    ev = emb[j, v, :, c]  # (bsz, K)
                    sum_vec += ev
                    sum_sq += ev * ev
                inter = 0.5 * np.sum(sum_vec * sum_vec - sum_sq, axis=1)
                logits[:, c] += inter

            # softmax + cross-entropy gradient
            maxlog = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxlog)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # (bsz, C)

            # gradients
            g_emb = np.zeros_like(emb)
            g_lin = np.zeros_like(lin)
            g_bias = np.zeros_like(bias)

            for c in range(C):
                g_bias[c] = grad_logits[:, c].sum()
                for j in range(d):
                    v = xb[:, j]
                    g_lin[j, v, c] += np.bincount(v, weights=grad_logits[:, c], minlength=256)
                # interaction gradients
                # sum_vec and sum_sq already computed per class in forward; recompute for backward
                sum_vec = np.zeros((bsz, K), np.float32)
                for j in range(d):
                    v = xb[:, j]
                    sum_vec += emb[j, v, :, c]
                # dL/dv = grad_logits[:,c][:,None] * (sum_vec - emb[j,v,:,c])
                for j in range(d):
                    v = xb[:, j]
                    ev = emb[j, v, :, c]
                    grad = grad_logits[:, c, None] * (sum_vec - ev)
                    # accumulate into g_emb[j, v, :, c]
                    for k in range(K):
                        g_emb[j, v, k, c] += np.bincount(v, weights=grad[:, k], minlength=256)

            grads = [g_emb, g_lin, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # L2 regularization (weight decay)
                if i != 2:  # no decay on bias
                    p -= LR * L2 * p

    # pack weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += emb.astype("<f4").tobytes()
    out += lin.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index.
 * Weights format: magic 0x464D3130, int32 d, K, C; float32 emb[d][256][K][C], lin[d][256][C], bias[C]. */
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
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16L
        + (long)d * 256 * K * C * 4L   // emb
        + (long)d * 256 * C * 4L       // lin
        + (long)C * 4L;                // bias
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *lin = emb + (long)d * 256 * K * C;
    const float *bias = lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = bias[c];
            // linear
            for (int j = 0; j < d; j++) {
                score += lin[((long)j * 256 + xi[j]) * C + c];
            }
            // interaction
            float sum_vec[16]; // K <= 16 in practice
            float sum_sq[16];
            for (int kk = 0; kk < K; kk++) { sum_vec[kk] = 0.0f; sum_sq[kk] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *ev = emb + (((long)j * 256 + xi[j]) * K + 0) * C + c;
                for (int kk = 0; kk < K; kk++) {
                    float v = ev[kk * C];
                    sum_vec[kk] += v;
                    sum_sq[kk] += v * v;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += sum_vec[kk] * sum_vec[kk] - sum_sq[kk];
            score += 0.5f * inter;

            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```