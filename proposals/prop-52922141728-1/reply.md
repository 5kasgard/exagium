```hypothesis
The anomaly windows are 64-sample quantized noisy sinusoids with 10% injected anomalies (spike, level shift, frequency change). A linear model on raw bytes ignores the strong periodic structure. This family projects each window onto the dominant sinusoidal frequency (estimated from normal training windows) and its harmonic, plus the DC component, yielding 5 features. A logistic regression on these features captures the sinusoidal manifold and detects anomalies as deviations in frequency, amplitude, or DC. It should exceed label-linear accuracy (0.9695) with far fewer operations per item (≈5*64=320 multiply-adds vs 64*256=16384 table lookups). Failure would be if the dominant frequency is not stable across normal windows, or if anomalies do not manifest in these features.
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]          # 64

    # Convert bytes to float: (x+4)/8*255 -> x = byte/255*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Estimate dominant frequency from normal windows (label 0)
    normal = X[y == 0]
    if len(normal) == 0:
        normal = X

    # Average magnitude spectrum
    spectra = np.fft.rfft(normal, axis=1)                 # (n_normal, 33) complex
    mag = np.abs(spectra).mean(axis=0)                    # (33,)
    mag[0] = 0                                            # ignore DC
    bin1 = int(np.argmax(mag))                            # 1..32
    bin2 = 2 * bin1
    if bin2 > d // 2:                                     # Nyquist bin (32) is max
        bin2 = 0

    # Precompute cosine/sine tables for the two bins (matching numpy rfft convention)
    n = np.arange(d, dtype=np.float32)
    cos0 = np.cos(2 * np.pi * bin1 * n / d)
    sin0 = -np.sin(2 * np.pi * bin1 * n / d)
    if bin2 > 0:
        cos1 = np.cos(2 * np.pi * bin2 * n / d)
        sin1 = -np.sin(2 * np.pi * bin2 * n / d)
    else:
        cos1 = np.zeros(d, dtype=np.float32)
        sin1 = np.zeros(d, dtype=np.float32)

    # Compute 5 features per window: mean, real0, imag0, real1, imag1
    mean_feat = X.mean(axis=1)
    real0 = X @ cos0
    imag0 = X @ sin0
    real1 = X @ cos1
    imag1 = X @ sin1
    features = np.stack([mean_feat, real0, imag0, real1, imag1], axis=1).astype(np.float32)  # (n, 5)

    # Standardize features using all training data
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    features = (features - feat_mean) / feat_std

    # Train logistic regression with Adam (same hyperparams as label-linear)
    n, k = features.shape                                 # k=5
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = features[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights file
    # Header: magic(4), d(4), num_features(4), C(4), bin1(1), bin2(1), pad(2) = 20 bytes
    magic = 0x53494E46  # "SINF"
    num_features = 5
    header = struct.pack("<4I 2B 2x", magic, d, num_features, C, bin1, bin2)

    body = bytearray()
    body += feat_mean.astype("<f4").tobytes()
    body += feat_std.astype("<f4").tobytes()
    body += cos0.astype("<f4").tobytes()
    body += sin0.astype("<f4").tobytes()
    body += cos1.astype("<f4").tobytes()
    body += sin1.astype("<f4").tobytes()
    body += W.astype("<f4").tobytes()
    body += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)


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

    // Parse header
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x53494E46) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int num_features = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int C = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    uint8_t bin1 = wb[16];
    uint8_t bin2 = wb[17];
    // reserved bytes at 18,19

    if (d != 64 || num_features != 5 || C != 2) { fprintf(stderr, "bad header values\n"); return 3; }

    // Expected file size: 20 + 5*4*2 + 64*4*4 + 5*2*4 + 2*4 = 20 + 40 + 1024 + 40 + 8 = 1132
    long expected = 20 + 40 + 1024 + 40 + 8;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *feat_mean = p; p += 5;
    const float *feat_std  = p; p += 5;
    const float *cos0 = p; p += 64;
    const float *sin0 = p; p += 64;
    const float *cos1 = p; p += 64;
    const float *sin1 = p; p += 64;
    const float *W = p; p += 5 * 2;   // row-major: W[feature][class]
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float feat[5];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert bytes to float: (byte/255)*8 - 4
        float sum = 0.0f;
        float xf[64];
        for (int j = 0; j < 64; j++) {
            float v = xi[j] * (1.0f/255.0f) * 8.0f - 4.0f;
            xf[j] = v;
            sum += v;
        }
        feat[0] = sum / 64.0f;          // mean

        // Dot products
        float r0 = 0.0f, i0 = 0.0f, r1 = 0.0f, i1 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            r0 += v * cos0[j];
            i0 += v * sin0[j];
            r1 += v * cos1[j];
            i1 += v * sin1[j];
        }
        feat[1] = r0;
        feat[2] = i0;
        feat[3] = r1;
        feat[4] = i1;

        // Standardize
        for (int f = 0; f < 5; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Linear layer
        for (int c = 0; c < 2; c++) {
            float acc = b[c];
            for (int f = 0; f < 5; f++) {
                acc += feat[f] * W[f * 2 + c];
            }
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```