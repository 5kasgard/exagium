```hypothesis
Family: label-dft. The task is detecting anomalies (spikes, level shifts, frequency changes) in 64-sample noisy sinusoids quantized to bytes. The label-linear baseline standardizes each byte position independently, destroying the temporal waveform structure essential for identifying sinusoidal anomalies. This family computes DFT magnitudes (33 coefficients) from the de-quantized waveform, standardizes those spectral features, and trains a logistic regression. The spectral representation naturally isolates frequency-content changes caused by all three anomaly types. Failure would show if anomalies only affect phase (not magnitude) or if noise buries spectral peaks.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FFT = 33  # rfft of 64 real samples gives 33 coefficients (0..32)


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
    assert d == 64

    rng = np.random.default_rng(SEED)

    # De-quantize: (byte/255)*8 - 4  -> approx [-4, 4]
    scale = 8.0 / 255.0
    offset = -4.0
    X_float = X_bytes.astype(np.float32) * scale + offset  # [n, 64]

    # DFT magnitudes via rfft
    X_fft = np.fft.rfft(X_float, axis=1)          # [n, 33] complex
    X_mag = np.abs(X_fft).astype(np.float32)      # [n, 33]

    # Standardize spectral features
    feat_mean = X_mag.mean(axis=0)
    feat_std = X_mag.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_feat = (X_mag - feat_mean) / feat_std       # [n, 33]

    n, k = X_feat.shape
    assert k == N_FFT

    # Logistic regression (linear head)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            idx = order[s:s + BATCH]
            z, yy = X_feat[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Precompute cos/sin tables for fast DFT in C
    cos_table = np.zeros((N_FFT, d), dtype=np.float32)
    sin_table = np.zeros((N_FFT, d), dtype=np.float32)
    for k_idx in range(N_FFT):
        for n_idx in range(d):
            angle = 2.0 * math.pi * k_idx * n_idx / d
            cos_table[k_idx, n_idx] = math.cos(angle)
            sin_table[k_idx, n_idx] = math.sin(angle)

    # Export: magic, d, K, C, rsv1, rsv2, scale, offset, mean[K], std[W], W[K,C], b[C], cos[K,d], sin[K,d]
    magic = 0x44465431  # "DFT1"
    out = struct.pack("<6i", magic, d, N_FFT, C, 0, 0)
    out += struct.pack("<2f", scale, offset)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x44465431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 33 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(hd + 6);
    float scale = ptr[0], offset = ptr[1]; ptr += 2;
    float *feat_mean = ptr; ptr += K;
    float *feat_std  = ptr; ptr += K;
    float *W = ptr; ptr += (long)K * C;
    float *b = ptr; ptr += C;
    float *cos_table = ptr; ptr += (long)K * d;
    float *sin_table = ptr; ptr += (long)K * d;

    long expected = 24 + 8 + 4L * (2*K + K*C + C + 2L*K*d);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_float = malloc(sizeof(float) * d);
    float *mag = malloc(sizeof(float) * K);
    float *feat = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) x_float[j] = xi[j] * scale + offset;

        for (int k_idx = 0; k_idx < K; k_idx++) {
            float real = 0.0f, imag = 0.0f;
            const float *cos_row = cos_table + (long)k_idx * d;
            const float *sin_row = sin_table + (long)k_idx * d;
            for (int j = 0; j < d; j++) {
                real += x_float[j] * cos_row[j];
                imag += x_float[j] * sin_row[j];
            }
            mag[k_idx] = sqrtf(real * real + imag * imag);
        }

        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int k_idx = 0; k_idx < K; k_idx++) {
            feat[k_idx] = (mag[k_idx] - feat_mean[k_idx]) / feat_std[k_idx];
            for (int c = 0; c < C; c++) logits[c] += feat[k_idx] * W[(long)k_idx * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```