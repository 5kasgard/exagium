```hypothesis
label-poly2: Degree-2 polynomial logistic regression on z-scored pixel features.
Pixel interactions (strokes, corners) are critical for digit recognition; quadratic terms
capture these while staying deterministic and fast. With 64 features, 2144 polynomial
terms (64 linear + 2080 quadratic) regularized by L2=1e-4 should exceed linear's 96.1%
accuracy. Failure: dev accuracy ≤ 0.9613 (overfits 2867 samples despite regularization).
```
```python
"""label-poly2: Degree-2 polynomial logistic regression for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Z-scores each byte feature, builds all linear + pairwise (incl. squares) terms,
trains multinomial logistic regression with Adam (lr=3e-3, L2=1e-4)."""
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
    d = card["input"]["bytes"]
    n = X.shape[0]
    
    rng = np.random.default_rng(SEED)
    
    # Z-score parameters per feature
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    
    # Lookup table: Z_table[j, v] for v in 0..255
    Z_table = ((np.arange(256, dtype=np.float32) - mu[:, None]) / sigma[:, None]).astype(np.float32)
    
    # Linear features for all samples
    Z_lin = Z_table[np.arange(d), X.T].T  # (n, d)
    
    # Polynomial features: linear + quadratic (incl. squares)
    k = d + d * (d + 1) // 2
    poly = np.zeros((n, k), dtype=np.float32)
    poly[:, :d] = Z_lin
    idx = d
    for i in range(d):
        for j in range(i, d):
            poly[:, idx] = Z_lin[:, i] * Z_lin[:, j]
            idx += 1
    assert idx == k
    
    # Initialize weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)
    
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            Xb = poly[idx_batch]
            yb = y[idx_batch]
            
            S = Xb @ W + b
            g = softmax_grad(S, yb)
            
            grad_W = Xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            
            t += 1
            for p, gr, (m, v) in zip(params, [grad_W, grad_b], state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    # Save: magic, d, k, C, mu[d], sigma[d], W[k*C], b[C]
    magic = 0x504F4C32  # "POL2"
    out = struct.pack("<4i", magic, d, k, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-poly2: Degree-2 polynomial logistic regression.
 * ./infer weights.bin in.rec N
 * Weights: magic(POL2), d, k, C, mu[d], sigma[d], W[k*C], b[C] (all float32 LE).
 * Input: d bytes per record. Output: 1 byte class per record. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    int expected_k = d + d * (d + 1) / 2;
    if (d != 64 || k != expected_k || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    
    size_t offset = 16;
    float *mu = (float *)(wb + offset); offset += d * sizeof(float);
    float *sigma = (float *)(wb + offset); offset += d * sizeof(float);
    float *W = (float *)(wb + offset); offset += (size_t)k * C * sizeof(float);
    float *b = (float *)(wb + offset); offset += C * sizeof(float);
    if (offset != (size_t)nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *poly = malloc(k * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        
        // Z-score
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sigma[j];
        }
        
        // Polynomial features: linear + quadratic
        int idx = 0;
        for (int j = 0; j < d; j++) poly[idx++] = z[j];
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                poly[idx++] = z[i1] * z[i2];
            }
        }
        
        // Scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < k; f++) {
            float pf = poly[f];
            if (pf != 0.0f) {
                for (int c = 0; c < C; c++) {
                    scores[c] += pf * W[(size_t)f * C + c];
                }
            }
        }
        
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    
    free(z); free(poly); free(scores);
    return 0;
}
```