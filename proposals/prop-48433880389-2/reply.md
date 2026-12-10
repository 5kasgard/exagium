```hypothesis
Family: label-fm (Factorization Machine, rank-8)
Why: Adult income classification benefits from pairwise feature interactions (e.g., education×occupation, marital-status×relationship). FM captures these with O(d·K) inference cost (d=14 features, K=8 factors) using per-value embeddings, while retaining the linear model's speed. The 14-byte quantized input maps directly to embedding tables—no feature expansion needed.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2000 (2× label-mlp16 cost), indicating interactions don't justify the compute.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
FM with rank K=8, per-class embeddings. Adam lr=3e-3, L2=1e-5, batch=256, epochs=min(50, ceil(600000/n)).
Weights: magic 0x464D3130, d, K, C; float32 bias[C], W[d,256,C], V[d,256,C,K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-5, 256, 600000, 50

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
    
    rng = np.random.default_rng(SEED)
    
    # Parameters: bias[C], W[d,256,C], V[d,256,C,K]
    bias = np.zeros(C, np.float32)
    W = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)
    
    params = [bias, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    n = X.shape[0]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = len(yb)
            
            # Forward
            linear = bias.copy()
            for j in range(d):
                linear += W[j, xb[:, j]]
            
            sum_v = np.zeros((B, C, K), np.float32)
            sum_v2 = np.zeros((B, C, K), np.float32)
            for j in range(d):
                vj = V[j, xb[:, j]]
                sum_v += vj
                sum_v2 += vj * vj
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=2)
            
            scores = linear + interaction
            
            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B
            
            # Backward
            g_bias = grad_scores.sum(axis=0)
            
            g_W = np.zeros_like(W)
            for j in range(d):
                for b in range(B):
                    v = xb[b, j]
                    g_W[j, v] += grad_scores[b]
            
            g_V = np.zeros_like(V)
            for j in range(d):
                for b in range(B):
                    v = xb[b, j]
                    gv = grad_scores[b]
                    sv = sum_v[b]
                    Vjv = V[j, v]
                    coeff = gv[:, np.newaxis] * (sv - Vjv)
                    g_V[j, v] += coeff
            
            # Adam update with L2 on W and V
            t += 1
            grads = [g_bias, g_W + L2 * W, g_V + L2 * V]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Save
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (rank-K) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic 0x464D3130, d, K, C; float32 bias[C], W[d,256,C], V[d,256,C,K]. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) {
        fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * (C + (long)d * 256 * C + (long)d * 256 * C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += C;
    const float *W = p; p += (long)d * 256 * C;
    const float *V = p;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v2 = malloc(sizeof(float) * C * K);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        
        for (int j = 0; j < d; j++) {
            const float *wj = W + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += wj[c];
        }
        
        for (int c = 0; c < C; c++)
            for (int f = 0; f < K; f++)
                sum_v[c * K + f] = sum_v2[c * K + f] = 0.0f;
        
        for (int j = 0; j < d; j++) {
            const float *vj = V + (((long)j * 256 + xi[j]) * C) * K;
            for (int c = 0; c < C; c++) {
                const float *vc = vj + (long)c * K;
                for (int f = 0; f < K; f++) {
                    float val = vc[f];
                    sum_v[c * K + f] += val;
                    sum_v2[c * K + f] += val * val;
                }
            }
        }
        
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_v[c * K + f];
                float sv2 = sum_v2[c * K + f];
                inter += 0.5f * (sv * sv - sv2);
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