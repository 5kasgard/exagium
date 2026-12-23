```hypothesis
Family: label-dct16-linear. The first 16 DCT coefficients of the dequantized signal capture the sinusoidal structure and anomaly signatures (spikes → high-frequency energy, level shifts → DC/low-frequency change, frequency changes → mid-frequency shift). A linear model on these 16 coefficients is more parameter-efficient and noise-robust than per-byte linear, and should achieve higher accuracy. If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 16  # number of DCT coefficients to keep
N = 64  # input length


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
    n, d = X_bytes.shape
    assert d == N

    # Dequantize: x = (byte/255.0)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Orthonormal DCT-II basis for first K coefficients
    k_idx = np.arange(K).reshape(-1, 1)
    n_idx = np.arange(N).reshape(1, -1)
    basis = np.cos(np.pi * k_idx * (n_idx + 0.5) / N).astype(np.float32)
    scale = np.ones(K, dtype=np.float32)
    scale[0] = np.sqrt(1.0 / N)
    scale[1:] = np.sqrt(2.0 / N)
    basis = basis * scale[:, np.newaxis]

    # Features: (n, K)
    feats = X @ basis.T

    # Z-score per feature
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std == 0] = 1.0
    feats_z = (feats - mean) / std

    # Train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = np.zeros((K, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad = probs
            grad[np.arange(len(yy)), yy] -= 1.0
            grad /= len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, K, H=0, C, mean[K], std[K], W[K*C], b[C]
    magic = 0x44435431  # 'DCT1'
    out = struct.pack("<4i", magic, K, 0, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3];
    if (K != 16 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)K * 4 * 2 + (size_t)K * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + K;
    const float *W    = std + K;
    const float *b    = W + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute orthonormal DCT-II basis for K=16, N=64 */
    float basis[16 * 64];
    for (int k = 0; k < 16; k++) {
        float scale = (k == 0) ? sqrtf(1.0f / 64.0f) : sqrtf(2.0f / 64.0f);
        for (int n = 0; n < 64; n++) {
            basis[k * 64 + n] = scale * cosf(M_PI * k * (n + 0.5f) / 64.0f);
        }
    }

    float feat[16], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Dequantize and compute DCT coefficients */
        for (int j = 0; j < 16; j++) feat[j] = 0.0f;
        for (int n = 0; n < 64; n++) {
            float val = (xi[n] / 255.0f) * 8.0f - 4.0f;
            for (int j = 0; j < 16; j++) feat[j] += val * basis[j * 64 + n];
        }

        /* Normalize */
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - mean[j]) / std[j];

        /* Linear classification */
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < 16; j++) s += feat[j] * W[j * 2 + c];
            score[c] = s;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```