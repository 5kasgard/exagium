```hypothesis
Family: label-dft-linear. Anomalies in sinusoidal signals (spike, level shift, frequency change) are more discriminative in the frequency domain. A linear classifier on normalized DFT magnitudes of the dequantized 64-sample window should outperform the per-byte linear baseline while remaining extremely fast at inference (only 33 features). Failure would be dev accuracy not exceeding label-linear or inference cost per item significantly higher.
```
```python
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
    d = card["input"]["bytes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Dequantize: (x+4)/8*255 -> x = byte/255*8 - 4
    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Real DFT magnitudes (un-normalized)
    X_dft = np.abs(np.fft.rfft(X_float, axis=1))  # (n, d//2+1)
    num_features = X_dft.shape[1]

    # Normalize features
    mean = X_dft.mean(axis=0)
    std = X_dft.std(axis=0)
    std[std == 0] = 1.0
    Z = ((X_dft - mean) / std).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    # Linear model (Xavier init)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ grad_scores + L2 * W
            grad_b = grad_scores.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Precompute DFT twiddle tables for inference (cos, sin for each k, n)
    cos_table = np.zeros((num_features, d), dtype=np.float32)
    sin_table = np.zeros((num_features, d), dtype=np.float32)
    for k_idx in range(num_features):
        for n_idx in range(d):
            angle = 2 * math.pi * k_idx * n_idx / d
            cos_table[k_idx, n_idx] = math.cos(angle)
            sin_table[k_idx, n_idx] = math.sin(angle)

    # Write weights: magic, d, num_features, C, mean, std, W (C x k), b, cos_table, sin_table
    magic = 0x4446544C  # 'DFTL'
    out = struct.pack("<4i", magic, d, num_features, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes()  # row-major: C rows, k cols
    out += b.astype("<f4").tobytes()
    out += cos_table.astype("<f4").tobytes()
    out += sin_table.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4446544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_features = hd[2], C = hd[3];
    if (d != 64 || num_features != 33 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * (num_features * 2 + (long)C * num_features + C + (long)num_features * d * 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float *mean = ptr; ptr += num_features;
    float *std  = ptr; ptr += num_features;
    float *W    = ptr; ptr += (long)C * num_features;   // row-major: W[c][k]
    float *b    = ptr; ptr += C;
    float *cos_table = ptr; ptr += (long)num_features * d;
    float *sin_table = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * num_features);
    float *scores   = malloc(sizeof(float) * C);
    float *x_float  = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize
        for (int j = 0; j < d; j++)
            x_float[j] = (xi[j] * (8.0f / 255.0f)) - 4.0f;

        // DFT magnitudes using precomputed tables
        for (int k_idx = 0; k_idx < num_features; k_idx++) {
            float re = 0.0f, im = 0.0f;
            const float *cos_row = cos_table + (long)k_idx * d;
            const float *sin_row = sin_table + (long)k_idx * d;
            for (int n_idx = 0; n_idx < d; n_idx++) {
                re += x_float[n_idx] * cos_row[n_idx];
                im -= x_float[n_idx] * sin_row[n_idx];   // e^{-i angle}
            }
            features[k_idx] = sqrtf(re * re + im * im);
        }

        // Normalize
        for (int k_idx = 0; k_idx < num_features; k_idx++)
            features[k_idx] = (features[k_idx] - mean[k_idx]) / std[k_idx];

        // Linear classifier
        for (int c = 0; c < C; c++) {
            scores[c] = b[c];
            for (int k_idx = 0; k_idx < num_features; k_idx++)
                scores[c] += features[k_idx] * W[(long)c * num_features + k_idx];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```