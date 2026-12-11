```hypothesis
label-rff: Random Fourier Features (RFF) approximating an RBF kernel, followed by a linear classifier.
The 8x8 optdigits pixels have local spatial structure that linear models miss; RFF captures non-linear
similarity (strokes, loops) with a fast explicit map. Fixed seed, deterministic W/b projection, then
Adam on the RFF features. Expects >97% dev accuracy (beating label-linear 96.1%) at ~10k Ir/item
(comparable to label-mlp16). Fails if accuracy <96.5% or Ir/item >20k.
```
```python
"""label-rff: Random Fourier Features + Linear for optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori; could be tuned on last 20% of train)
D = 256          # Number of RFF components
GAMMA = 1.0 / 64 # RBF kernel bandwidth parameter (1/(2*sigma^2))
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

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
    n, d = X_bytes.shape
    C = card["classes"]

    # Standardize per feature on full training set (deterministic)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_std = (X - mean) / std

    rng = np.random.default_rng(SEED)
    # RFF projection: W ~ N(0, gamma*I), b ~ Uniform(0, 2pi)
    W_rff = (rng.normal(0.0, math.sqrt(GAMMA), (D, d))).astype(np.float32)
    b_rff = (rng.uniform(0.0, 2*math.pi, D)).astype(np.float32)
    scale = math.sqrt(2.0 / D)

    # Compute RFF features Z = cos(X_std @ W_rff.T + b_rff) * scale
    Z = np.cos(X_std @ W_rff.T + b_rff) * scale  # (n, D)

    # Train linear classifier on Z with Adam (same as label-linear but input dim D)
    W2 = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W2 + b2
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W2 = z.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            grads = [grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, C, mean[d], std[d], W_rff[D][d], b_rff[D], W2[D][C], b2[C]
    magic = 0x52464631  # 'RFF1'
    header = struct.pack("<4i", magic, d, D, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_rff.astype("<f4").tobytes() +
        b_rff.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: magic(0x52464631), d, D, C,
 *   mean[d], std[d], W_rff[D][d], b_rff[D], W2[D][C], b2[C] (all float32, row-major). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52464631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected size: 16 header + 4*(d + d + D*d + D + D*C + C)
    long expected = 16 + 4L * (2L*d + (long)D*d + D + (long)D*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *W_rff = ptr; ptr += (long)D * d;
    float *b_rff = ptr; ptr += D;
    float *W2 = ptr; ptr += (long)D * C;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(sizeof(float) * d);
    float *z = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize
        for (int j = 0; j < d; j++) x_std[j] = (xi[j] - mean[j]) / std[j];

        // RFF projection: z = cos(x_std @ W_rff.T + b_rff) * sqrt(2/D)
        float scale = sqrtf(2.0f / D);
        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *wrow = W_rff + (long)u * d;
            for (int j = 0; j < d; j++) sum += x_std[j] * wrow[j];
            z[u] = cosf(sum) * scale;
        }

        // Linear classifier
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int u = 0; u < D; u++) {
            float zu = z[u];
            const float *w2row = W2 + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += zu * w2row[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```