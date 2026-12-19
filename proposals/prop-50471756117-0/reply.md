```hypothesis
Family: label-dct (DCT features + linear classifier). Sinusoids are sparse in DCT domain; anomalies (spikes, level shifts, frequency changes) perturb specific low/high-frequency coefficients. A linear model on the first 16 DCT coefficients (plus 4 high-freq for spikes) should separate classes better than per-byte linear. Failure: if quantization to bytes destroys phase information needed for DCT sparsity, or if anomalies don't shift coefficients distinctively.
```
```python
"""label-dct: DCT-II features + linear classifier for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Dequantizes bytes to approx original range, computes DCT-II, keeps first K_low + K_high coefficients,
standardizes, trains logistic regression with Adam (deterministic). Exports: magic, d, K, C,
float32 mean[K], std[K], W[K][C], b[C], and cosine table for inference."""
import json, math, struct, sys

import numpy as np

K_LOW, K_HIGH = 16, 4          # DCT coefficients to keep (low freq + high freq for spikes)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44435431             # 'DCT1' little-endian
D = 64                         # input length (fixed by task)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct2_matrix(n):
    """Return DCT-II matrix (n x n) as float32."""
    i = np.arange(n).reshape(-1, 1)
    j = np.arange(n).reshape(1, -1)
    m = np.cos(np.pi / n * (j + 0.5) * i).astype(np.float32)
    m[0] *= 1.0 / math.sqrt(2.0)
    return m * math.sqrt(2.0 / n)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Dequantize: byte = clip(round((x+4)/8*255), 0, 255)  =>  x ≈ (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0)

    # DCT-II
    DCT = dct2_matrix(D)                     # (D, D)
    X_dct = X @ DCT.T                        # (n, D)

    # Select coefficients: first K_LOW + last K_HIGH
    K = K_LOW + K_HIGH
    idx = np.concatenate([np.arange(K_LOW), np.arange(D - K_HIGH, D)])
    Z = X_dct[:, idx].astype(np.float32)     # (n, K)

    # Standardize per coefficient
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s + BATCH]
            z, yy = Z[idx_b], y[idx_b]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    # Cosine table for inference: cos(pi/D * (j+0.5) * i) for i in idx, j in 0..D-1
    # Stored as float32[K][D]
    cos_table = DCT[idx, :].astype(np.float32)  # (K, D)

    out = struct.pack("<4i", MAGIC, D, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += cos_table.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dct inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized sinusoids). Output: 1 byte class (0/1).
 * Weights format (little-endian):
 *   int32 magic(0x44435431), d(64), K, C
 *   float32 mu[K], sd[K], cos[K][d], W[K][C], b[C]
 * Computes DCT-II on selected K coefficients, standardizes, linear classify. */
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
    if (nw < 16 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * K + (long)K * d + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + K;
    const float *cos = sd + K;                 // [K][d]
    const float *W  = cos + (long)K * d;       // [K][C]
    const float *b  = W + (long)K * C;         // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * K);
    float *sc = malloc(sizeof(float) * C);
    float *x_f = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize: x_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f
        for (int j = 0; j < d; j++) x_f[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // DCT-II on selected K coefficients: z[u] = sum_j cos[u][j] * x_f[j]
        for (int u = 0; u < K; u++) {
            float acc = 0.0f;
            const float *cu = cos + (long)u * d;
            for (int j = 0; j < d; j++) acc += cu[j] * x_f[j];
            z[u] = (acc - mu[u]) / sd[u];      // standardize
        }

        // Linear classification
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int u = 0; u < K; u++) {
            float zu = z[u];
            for (int c = 0; c < C; c++) sc[c] += zu * W[(long)u * C + c];
        }

        unsigned char best = (sc[1] > sc[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```