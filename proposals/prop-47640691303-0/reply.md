```hypothesis
Family: label-rff (Random Fourier Features + linear layer).  
Why: The 8x8 optdigits pixels (0..16) lie on a nonlinear manifold; an RBF kernel is known to work well. RFF approximates the RBF kernel with a fast explicit feature map. A fixed random projection (cosine) followed by a trained linear layer gives nonlinear accuracy near kernel methods but with O(D*d) inference (D=128, d=64).  
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
D = 128                 # number of random Fourier features
SEED = 42               # deterministic seed for everything
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
LENGTHSCALE = 1.0       # RBF lengthscale (input scaled to [0,1])

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    # read raw bytes (0..16)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # normalize to [0,1]
    Xf = X.astype(np.float32) / 16.0

    rng = np.random.default_rng(SEED)

    # Random Fourier Features: W_rff ~ N(0, 1/lengthscale^2), b_rff ~ U[0, 2π]
    W_rff = rng.normal(0.0, 1.0 / LENGTHSCALE, (D, d)).astype(np.float32)
    b_rff = rng.uniform(0.0, 2.0 * math.pi, D).astype(np.float32)

    # Precompute RFF features for all training data
    Z = np.sqrt(2.0 / D) * np.cos(Xf @ W_rff.T + b_rff)   # (n, D)

    # Train linear layer on Z with Adam (same as label-linear)
    n, k = Z.shape
    W_lin = np.zeros((k, C), np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W_lin + b_lin
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W_lin, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Precompute lookup table T[j][v] = W_rff[:, j] * (v/16) for v=0..16
    T = np.zeros((d, 17, D), dtype=np.float32)
    for j in range(d):
        for v in range(17):
            T[j, v] = W_rff[:, j] * (v / 16.0)

    # Pack weights file
    # Magic: 0x52464631 ('RFF1'), d, D, C
    header = struct.pack("<4i", 0x52464631, d, D, C)
    # T: d * 17 * D floats
    body = T.astype("<f4").tobytes()
    # b_rff: D floats
    body += b_rff.astype("<f4").tobytes()
    # W_lin: D * C floats
    body += W_lin.astype("<f4").tobytes()
    # b_lin: C floats
    body += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixel counts 0..16). Output: 1 byte class 0..9. */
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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || C != 10 || D <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 17 * D + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T   = (const float *)(hd + 4);
    const float *b_rff = T + (long)d * 17 * D;
    const float *W_lin = b_rff + D;
    const float *b_lin = W_lin + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    if (!acc || !scores) { fprintf(stderr, "oom\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // accumulate RFF projection using lookup table
        for (int u = 0; u < D; u++) acc[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v > 16) v = 16;               // clamp just in case
            const float *t = T + ((long)j * 17 + v) * D;
            for (int u = 0; u < D; u++) acc[u] += t[u];
        }
        // add bias, cosine, scaling
        const float scale = sqrtf(2.0f / D);
        for (int u = 0; u < D; u++) acc[u] = cosf(acc[u] + b_rff[u]) * scale;

        // linear layer
        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int u = 0; u < D; u++) {
            float a = acc[u];
            for (int c = 0; c < C; c++) scores[c] += a * W_lin[(long)u * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```