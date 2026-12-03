```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed categorical/ordinal features. This family should beat label-linear (0.8524) by capturing interactions without the cost of a full MLP. If dev accuracy ≤ 0.8524, the family fails.
```
```python
import json, math, struct, sys

import numpy as np

K = 8                 # embedding dimension
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D4144    # "FMAD"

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
    # parameters per class: w0[C], w[C, d, 256], V[C, d, 256, K]
    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(batch_idx):
        # batch_idx: (B,) indices
        B = len(batch_idx)
        x = X[batch_idx]  # (B, d)
        # linear term
        lin = w0 + np.sum(w[:, np.arange(d), x.T], axis=1).T  # (B, C)
        # interaction term
        # sum_v = sum_j V[:, j, x_j, :]  -> (B, C, K)
        sum_v = np.sum(V[:, np.arange(d), x.T], axis=1)  # (B, C, K)
        # sum_v_sq = sum_j V[:, j, x_j, :]^2
        sum_v_sq = np.sum(V[:, np.arange(d), x.T]**2, axis=1)  # (B, C, K)
        inter = 0.5 * np.sum(sum_v**2 - sum_v_sq, axis=2)  # (B, C)
        return lin + inter  # (B, C)

    def backward(batch_idx, scores, yb):
        B = len(batch_idx)
        x = X[batch_idx]  # (B, d)
        # softmax gradient
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B  # (B, C)

        # gradients
        gw0 = probs.sum(axis=0)  # (C,)
        gw = np.zeros_like(w)
        gV = np.zeros_like(V)

        # linear gradient
        for j in range(d):
            vals = x[:, j]  # (B,)
            for c in range(C):
                gw[c, j, vals] += probs[:, c]

        # interaction gradient
        # For each example, for each class, for each factor f:
        # dL/dV_{c,j,v,f} = probs_{b,c} * (sum_v_{b,c,f} - V_{c,j,v,f})
        # We can compute sum_v per example, class, factor
        sum_v = np.sum(V[:, np.arange(d), x.T], axis=1)  # (B, C, K)
        for j in range(d):
            vals = x[:, j]  # (B,)
            for c in range(C):
                for f in range(K):
                    # gradient for V[c, j, vals[b], f]
                    diff = probs[:, c] * (sum_v[:, c, f] - V[c, j, vals, f])
                    np.add.at(gV[c, j, :, f], vals, diff)

        # L2 regularization
        gw += L2 * w
        gV += L2 * V
        return [gw0, gw, gV]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            scores = forward(idx)
            grads = backward(idx, scores, y[idx])
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, K, C; then w0, w, V (all float32 little-endian)
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x464D4144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w  = p; p += (long)C * d * 256;
    const float *V  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v_sq = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = w0[c];
            for (int f = 0; f < K; f++) {
                sum_v[c * K + f] = 0.0f;
                sum_v_sq[c * K + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                score[c] += w[(long)c * d * 256 + j * 256 + v];
                const float *Vcjv = V + ((long)c * d * 256 + j * 256 + v) * K;
                for (int f = 0; f < K; f++) {
                    float val = Vcjv[f];
                    sum_v[c * K + f] += val;
                    sum_v_sq[c * K + f] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                float sv = sum_v[c * K + f];
                score[c] += 0.5f * (sv * sv - sum_v_sq[c * K + f]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```