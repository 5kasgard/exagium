```hypothesis
Family: label-fm (factorization machine with positional embeddings).
Why: Character-level language modeling benefits from pairwise positional interactions (e.g., "th", "he", "in"). A factorization machine learns a k-dim embedding per (position, byte) and models all 120 position-pair interactions as dot products, then combines them with class-specific weights. This adds only ~16K embedding params and ~8K interaction weights over the linear baseline, capturing crucial n-gram structure at near-linear inference cost.
Failure signal: Dev accuracy ≤ 0.3375 (label-linear) or inference cost > 2× label-linear.
```
```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, d, C, k, num_pairs; then float32 arrays:
  W_lin[d][256][C], Emb[d][256][k], W_pair[num_pairs][C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D3130  # "FM10"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_grad(logits, y):
    # logits: [B, C], y: [B]
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    p = e / e.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1.0
    return (p / len(y)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # position pairs
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    P = len(pairs)  # 120 for d=16

    rng = np.random.default_rng(SEED)
    # params: W_lin[d,256,C], Emb[d,256,K], W_pair[P,C]
    W_lin = (rng.normal(0, 0.01, (d, 256, C)) * math.sqrt(2.0 / 256)).astype(np.float32)
    Emb = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(2.0 / 256)).astype(np.float32)
    W_pair = (rng.normal(0, 0.01, (P, C)) * math.sqrt(2.0 / P)).astype(np.float32)
    params = [W_lin, Emb, W_pair]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]      # [B, d]
            yb = y[idx]      # [B]
            B = len(yb)

            # Linear scores: [B, C]
            scores = np.zeros((B, C), np.float32)
            for p in range(d):
                v = xb[:, p]
                scores += W_lin[p, v]   # broadcasting: [B, C]

            # Pairwise interactions
            for pi, (p1, p2) in enumerate(pairs):
                v1 = xb[:, p1]
                v2 = xb[:, p2]
                # dot product of embeddings: [B, K] * [B, K] -> [B]
                e1 = Emb[p1, v1]   # [B, K]
                e2 = Emb[p2, v2]   # [B, K]
                dot = (e1 * e2).sum(axis=1)   # [B]
                scores += dot[:, None] * W_pair[pi]   # [B, C]

            # Gradient
            g = softmax_grad(scores, yb)   # [B, C]

            # Gradients for params
            grad_W_lin = np.zeros_like(W_lin)
            grad_Emb = np.zeros_like(Emb)
            grad_W_pair = np.zeros_like(W_pair)

            # Linear gradient
            for p in range(d):
                v = xb[:, p]
                # g.T @ one_hot(v)  -> [C, 256] but we want [256, C]
                # Equivalent: for each class c, for each value val, sum g[b,c] where v[b]==val
                # Use np.add.at
                np.add.at(grad_W_lin[p].T, v, g)   # grad_W_lin[p] is [256, C], .T is [C, 256]
                # Actually np.add.at on transposed view is tricky; do loop over batch
            # Simpler: loop over batch (B <= 64, d=16, C=65, K=4 - small)
            for b in range(B):
                for p in range(d):
                    val = xb[b, p]
                    grad_W_lin[p, val] += g[b]
                for pi, (p1, p2) in enumerate(pairs):
                    v1 = xb[b, p1]
                    v2 = xb[b, p2]
                    e1 = Emb[p1, v1]
                    e2 = Emb[p2, v2]
                    dot = (e1 * e2).sum()
                    grad_W_pair[pi] += g[b] * dot
                    # Emb gradients: d/dE1 = g * W_pair * E2, etc.
                    for c in range(C):
                        gw = g[b, c] * W_pair[pi, c]
                        grad_Emb[p1, v1] += gw * e2
                        grad_Emb[p2, v2] += gw * e1

            # L2 regularization
            grad_W_lin += L2 * W_lin
            grad_Emb += L2 * Emb
            grad_W_pair += L2 * W_pair

            grads = [grad_W_lin, grad_Emb, grad_W_pair]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: W_lin [d,256,C], Emb [d,256,K], W_pair [P,C]
    out = struct.pack("<5i", MAGIC, d, C, K, P)
    out += W_lin.astype("<f4").tobytes()
    out += Emb.astype("<f4").tobytes()
    out += W_pair.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x464D3130), d, C, K, P; then float32:
 *   W_lin[d][256][C], Emb[d][256][K], W_pair[P][C] */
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
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], P = hd[4];
    if (C < 1 || C > 256 || d < 1 || K < 1 || P != d * (d - 1) / 2) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * C + (long)d * 256 * K + (long)P * C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_lin = (const float *)(hd + 5);
    const float *Emb = W_lin + (long)d * 256 * C;
    const float *W_pair = Emb + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute position pairs
    int pair_p1[120], pair_p2[120];
    int pi = 0;
    for (int i = 0; i < d; i++) for (int j = i + 1; j < d; j++) {
        pair_p1[pi] = i; pair_p2[pi] = j; pi++;
    }

    float *scores = malloc(sizeof(float) * C);
    float *dot_buf = malloc(sizeof(float) * P);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int p = 0; p < d; p++) {
            const float *w = W_lin + ((long)p * 256 + xi[p]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        // Pairwise interactions
        for (pi = 0; pi < P; pi++) {
            int p1 = pair_p1[pi], p2 = pair_p2[pi];
            const float *e1 = Emb + ((long)p1 * 256 + xi[p1]) * K;
            const float *e2 = Emb + ((long)p2 * 256 + xi[p2]) * K;
            float dot = 0.0f;
            for (int kk = 0; kk < K; kk++) dot += e1[kk] * e2[kk];
            dot_buf[pi] = dot;
        }
        for (pi = 0; pi < P; pi++) {
            const float *wp = W_pair + (long)pi * C;
            float dot = dot_buf[pi];
            for (int c = 0; c < C; c++) scores[c] += dot * wp[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(scores); free(dot_buf);
    return 0;
}
```