```hypothesis
Family: label-lda (Linear Discriminant Analysis).
Why: Optdigits pixels are roughly Gaussian per class; LDA's generative assumption fits well with small data (2867 train). It yields a linear decision boundary like label-linear but with pooled covariance regularization, often matching MLP accuracy on this task. Inference is a single dense matrix-vector multiply (64×10) with z-scoring — smaller weights and lower latency than label-linear's lookup tables.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost ≥ label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
REG = 1e-3  # fixed regularization relative to average variance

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
    d = X.shape[1]
    n = X.shape[0]
    
    # Z-score per feature (ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd  # (n, d) float64
    
    # Class priors and means
    pi = np.zeros(C, np.float64)
    means = np.zeros((C, d), np.float64)
    for c in range(C):
        mask = (y == c)
        pi[c] = mask.sum() / n
        means[c] = Z[mask].mean(axis=0)
    
    # Pooled covariance
    Sigma = np.zeros((d, d), np.float64)
    for c in range(C):
        mask = (y == c)
        Zc = Z[mask] - means[c]
        Sigma += Zc.T @ Zc
    Sigma /= (n - C)
    
    # Regularize: lambda * trace(Sigma)/d * I
    lam = REG * np.trace(Sigma) / d
    Sigma.flat[::d+1] += lam
    
    # Solve Sigma * W^T = means^T  -> W = means @ inv(Sigma)
    W = np.linalg.solve(Sigma, means.T).T  # (C, d)
    
    # Biases: -0.5 * mu_c^T Sigma^{-1} mu_c + log pi_c
    b = -0.5 * np.sum(means * W, axis=1) + np.log(pi)
    
    # Save weights: magic, d, C, mu[d], sd[d], W[C*d], b[C] (all float32 little-endian)
    magic = 0x4C444131  # 'LDA1'
    out = struct.pack("<3i", magic, d, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12L + 8L * d + 4L * C * (d + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)C * d;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int c = 0; c < C; c++) scores[c] = b[c];
        
        for (int j = 0; j < d; j++) {
            float z = (xi[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) {
                scores[c] += z * W[(long)c * d + j];
            }
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```