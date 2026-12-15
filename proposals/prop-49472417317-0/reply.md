```hypothesis
Family: label-lda (Linear Discriminant Analysis with diagonal shrinkage).
Why: Optdigits pixels exhibit spatial correlation; LDA models a shared covariance structure that logistic regression (label-linear) ignores, while shrinkage (λ=0.1) stabilizes estimation on 2867 samples. Closed-form solution ensures determinism and fast training.
Failure sign: Dev accuracy ≤ 0.9613 (label-linear), indicating Gaussian assumption or linear boundary is insufficient for this task.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
SHRINKAGE = 0.1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]
    
    # Z-score encoding per feature
    means = np.zeros(d, np.float64)
    stds = np.zeros(d, np.float64)
    for j in range(d):
        v = X_bytes[:, j].astype(np.float64)
        mu = v.mean()
        sd = v.std()
        if sd == 0:
            sd = 1.0
        means[j] = mu
        stds[j] = sd
    
    X = (X_bytes.astype(np.float64) - means) / stds
    
    # Class priors and means in z-space
    pi = np.zeros(C, np.float64)
    mu_c = np.zeros((C, d), np.float64)
    for c in range(C):
        mask = (y == c)
        pi[c] = mask.sum() / n
        mu_c[c] = X[mask].mean(axis=0)
    
    # Pooled covariance
    S = np.zeros((d, d), np.float64)
    for c in range(C):
        mask = (y == c)
        Xc = X[mask] - mu_c[c]
        S += Xc.T @ Xc
    S /= (n - C)
    
    # Shrinkage toward diagonal
    lambda_ = SHRINKAGE
    diag_S = np.diag(np.diag(S))
    S_shrunk = (1 - lambda_) * S + lambda_ * diag_S
    
    # Ridge for numerical stability
    ridge = 1e-6
    S_shrunk += ridge * np.eye(d)
    
    # Invert
    Sinv = np.linalg.inv(S_shrunk)
    
    # Weights and biases
    W = Sinv @ mu_c.T  # d x C
    b = np.zeros(C, np.float64)
    for c in range(C):
        b[c] = -0.5 * mu_c[c] @ Sinv @ mu_c[c] + math.log(pi[c] + 1e-12)
    
    # Precompute lookup tables T[j][v][c] = ((v - means[j]) / stds[j]) * W[j, c]
    T = np.zeros((d, 256, C), np.float32)
    for j in range(d):
        scale = 1.0 / stds[j]
        offset = -means[j] * scale
        for v in range(256):
            z = v * scale + offset
            T[j, v, :] = z * W[j, :]
    
    # Pack weights
    # Magic: 0x4C444131 ("LDA1")
    # int32: magic, d, C, reserved
    # float32: lambda
    # float32: means[d], stds[d]
    # float32: T[d][256][C]
    # float32: bias[C]
    out = struct.pack("<4i", 0x4C444131, d, C, 0)
    out += struct.pack("<f", lambda_)
    out += means.astype(np.float32).tobytes()
    out += stds.astype(np.float32).tobytes()
    out += T.astype("<f4").tobytes()
    out += b.astype(np.float32).tobytes()
    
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float *pf = (float *)(hd + 4);
    float lambda = pf[0];
    float *means = pf + 1;
    float *stds = means + d;
    float *T = stds + d;
    float *bias = T + (long)d * 256 * C;
    long expected = 20 + 4L * d + 4L * d + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```