```hypothesis
Family: label-dft32 — linear classifier on the first 32 DFT magnitudes of the 64-sample window.
Why: Normal windows are noisy sinusoids; their energy concentrates in one DFT bin. Anomalies (spikes, level shifts, frequency changes) spread energy across bins or shift the peak. A linear model on low-frequency magnitudes captures this spectral signature with far fewer parameters than per-byte lookup tables.
Failure signal: If dev accuracy ≤ label-linear (≈90%?), the spectral features are not discriminative enough or the linear model is too weak.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 32  # number of DFT magnitudes to use (frequencies 0..31)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Convert to float: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    # Compute DFT magnitudes for first K frequencies
    X_fft = np.fft.rfft(X, axis=1)  # shape (n, 33)
    mag = np.abs(X_fft[:, :K])      # shape (n, K)
    # Normalize features
    mean = mag.mean(axis=0)
    std = mag.std(axis=0)
    std[std == 0] = 1.0
    Z = (mag - mean) / std
    # Train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    C = card["classes"]  # 2
    w = (rng.uniform(-1, 1, K) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.float32(0.0)
    params = [w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            g = (p - yy).astype(np.float32) / len(yy)
            grad_w = z.T @ g + L2 * w
            grad_b = g.sum()
            grads = [grad_w, np.array([grad_b], dtype=np.float32)]
            t += 1
            for i, (p_arr, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p_arr -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Precompute cos/sin tables for infer.c
    cos_table = np.zeros((K, d), dtype=np.float32)
    sin_table = np.zeros((K, d), dtype=np.float32)
    for k in range(K):
        for n_idx in range(d):
            angle = 2.0 * math.pi * k * n_idx / d
            cos_table[k, n_idx] = math.cos(angle)
            sin_table[k, n_idx] = math.sin(angle)
    # Write weights.bin
    # Magic: 0x44465431 ("DFT1")
    # int32: d, K, C (2), reserved (0)
    # float32: cos_table[K][d] (row-major)
    # float32: sin_table[K][d]
    # float32: mean[K]
    # float32: std[K]
    # float32: w[K]
    # float32: b[1]
    header = struct.pack("<4i", 0x44465431, d, K, 2)
    out = header
    out += cos_table.astype("<f4").tobytes()
    out += sin_table.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += np.array([b], dtype="<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44465431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];      // 64
    int K = hd[2];      // 32
    int C = hd[3];      // 2
    if (C != 2 || d != 64) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)K * d * 2 + K * 3 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    float *cos_table = (float *)(hd + 4);
    float *sin_table = cos_table + (long)K * d;
    float *mean = sin_table + (long)K * d;
    float *std = mean + K;
    float *w = std + K;
    float *b = w + K;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    float *feat = malloc(sizeof(float) * K);
    float *signal = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int n = 0; n < d; n++) {
            signal[n] = (xi[n] / 255.0f) * 8.0f - 4.0f;
        }
        for (int freq = 0; freq < K; freq++) {
            float sum_cos = 0.0f, sum_sin = 0.0f;
            const float *ct = cos_table + (long)freq * d;
            const float *st = sin_table + (long)freq * d;
            for (int n = 0; n < d; n++) {
                sum_cos += signal[n] * ct[n];
                sum_sin += signal[n] * st[n];
            }
            float mag = sqrtf(sum_cos * sum_cos + sum_sin * sum_sin);
            feat[freq] = (mag - mean[freq]) / std[freq];
        }
        float score = b[0];
        for (int freq = 0; freq < K; freq++) {
            score += w[freq] * feat[freq];
        }
        unsigned char out = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(feat);
    free(signal);
    if (x) free(x);
    return 0;
}
```