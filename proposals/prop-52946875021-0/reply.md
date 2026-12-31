```hypothesis
Family: label-featlinear (feature-engineered linear model).  
Why: Anomalies are defined as spike, level shift, or frequency change on a noisy sinusoid.  
Raw bytes lose phase invariance; engineered features (statistics of signal/differences + low-frequency FFT magnitudes) directly capture these perturbations.  
A linear model on 22 standardized features should outperform label-linear's per-position linear model.  
Failure: dev accuracy ≤ label-linear, or inference cost > 2× label-linear due to DFT.
```

```python
"""Feature-linear family for anomaly detection: engineered features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Features (22): mean/std/min/max of signal, 1st diff, 2nd diff; FFT magnitudes at bins 1..10.
Weight format: magic 0x46454C46, n_feat (i32), n_class (i32), float32 mean[22], std[22], W[22*2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 22
N_CLASS = 2
MAGIC = 0x46454C46  # "FELF"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(sig):  # sig: (64,) float32
    # signal stats
    f = np.zeros(N_FEAT, np.float32)
    f[0] = sig.mean()
    f[1] = sig.std()
    f[2] = sig.min()
    f[3] = sig.max()
    # first differences (63)
    d1 = sig[1:] - sig[:-1]
    f[4] = d1.mean()
    f[5] = d1.std()
    f[6] = d1.min()
    f[7] = d1.max()
    # second differences (62)
    d2 = d1[1:] - d1[:-1]
    f[8] = d2.mean()
    f[9] = d2.std()
    f[10] = d2.min()
    f[11] = d2.max()
    # FFT magnitudes bins 1..10 (real FFT of 64 real points -> 33 bins, 0..32)
    # Use numpy for training; C will replicate with precomputed cos/sin tables.
    fft = np.fft.rfft(sig)
    mags = np.abs(fft[1:11])  # bins 1..10
    f[12:22] = mags.astype(np.float32)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features
    X_feat = np.zeros((n, N_FEAT), np.float32)
    for i in range(n):
        sig = dequantize(X_bytes[i])
        X_feat[i] = compute_features(sig)

    # Standardize features
    mean = X_feat.mean(axis=0)
    std = X_feat.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_feat - mean) / std

    # Train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Feature-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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

/* Precomputed cos/sin tables for DFT bins 1..10, 64-point real signal. */
static float cos_table[10][64];
static float sin_table[10][64];

static void init_dft_tables() {
    for (int k = 1; k <= 10; k++) {
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * 3.14159265358979323846f * k * n / 64.0f;
            cos_table[k-1][n] = cosf(angle);
            sin_table[k-1][n] = sinf(angle);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 12 || hd[0] != 0x46454C46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 22 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * 2 + n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + n_feat;
    const float *W    = std + n_feat;          // [n_feat * n_class] row-major
    const float *b    = W + n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    init_dft_tables();

    float feat[22];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize to float signal[64]
        float sig[64];
        for (int j = 0; j < 64; j++) {
            sig[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Features 0-3: signal stats
        float sum = 0, sum2 = 0, mn = sig[0], mx = sig[0];
        for (int j = 0; j < 64; j++) {
            float v = sig[j];
            sum += v; sum2 += v * v;
            if (v < mn) mn = v; if (v > mx) mx = v;
        }
        float mean_sig = sum / 64.0f;
        float std_sig = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean_sig * mean_sig));
        feat[0] = mean_sig; feat[1] = std_sig; feat[2] = mn; feat[3] = mx;

        // Features 4-7: first differences (63)
        float d1[63];
        sum = 0; sum2 = 0; mn = 1e9; mx = -1e9;
        for (int j = 0; j < 63; j++) {
            float v = sig[j+1] - sig[j];
            d1[j] = v;
            sum += v; sum2 += v * v;
            if (v < mn) mn = v; if (v > mx) mx = v;
        }
        float mean_d1 = sum / 63.0f;
        float std_d1 = sqrtf(fmaxf(0.0f, sum2 / 63.0f - mean_d1 * mean_d1));
        feat[4] = mean_d1; feat[5] = std_d1; feat[6] = mn; feat[7] = mx;

        // Features 8-11: second differences (62)
        sum = 0; sum2 = 0; mn = 1e9; mx = -1e9;
        for (int j = 0; j < 62; j++) {
            float v = d1[j+1] - d1[j];
            sum += v; sum2 += v * v;
            if (v < mn) mn = v; if (v > mx) mx = v;
        }
        float mean_d2 = sum / 62.0f;
        float std_d2 = sqrtf(fmaxf(0.0f, sum2 / 62.0f - mean_d2 * mean_d2));
        feat[8] = mean_d2; feat[9] = std_d2; feat[10] = mn; feat[11] = mx;

        // Features 12-21: FFT magnitudes bins 1..10
        for (int b_idx = 0; b_idx < 10; b_idx++) {
            float re = 0, im = 0;
            const float *ct = cos_table[b_idx];
            const float *st = sin_table[b_idx];
            for (int j = 0; j < 64; j++) {
                re += sig[j] * ct[j];
                im -= sig[j] * st[j];  // DFT convention: exp(-i*2pi*k*n/N)
            }
            feat[12 + b_idx] = sqrtf(re * re + im * im);
        }

        // Standardize
        for (int f = 0; f < 22; f++) {
            feat[f] = (feat[f] - mean[f]) / std[f];
        }

        // Linear model: scores = feat @ W + b
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < 22; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```