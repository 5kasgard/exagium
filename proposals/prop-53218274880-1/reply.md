```hypothesis
Family: label-fft-linear. The anomaly task involves sinusoidal signals where anomalies are spikes, level shifts, or frequency changes. Raw bytes are poor at capturing frequency changes; FFT magnitudes directly represent spectral content. A linear model on 33 FFT magnitudes (normalized per feature) should detect frequency anomalies better than label-linear. If dev accuracy does not exceed label-linear, the spectral features add no value for this task.
```
```python
"""label-fft-linear: linear logistic regression on FFT magnitudes of 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4646544C, int32 d=33, H=0, C=2; then float32 mean[d], std[d], W[d*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4646544C  # 'FFTL' in little-endian
D_IN = 64
D_FFT = 33  # rfft of 64 real -> 33 complex magnitudes
CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    # card["input"]["bytes"] == 64, all types ordinal
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D_IN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Convert bytes to float signal: (x/255)*8 - 4
    X_float = (X_bytes.astype(np.float64) / 255.0) * 8.0 - 4.0

    # Compute FFT magnitudes (33 features)
    fft_vals = np.fft.rfft(X_float, axis=1)  # shape (n, 33) complex
    X = np.abs(fft_vals).astype(np.float64)   # magnitudes

    # Normalize per feature
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    n, d = X.shape
    assert d == D_FFT
    C = CLASSES
    rng = np.random.default_rng(SEED)

    # Linear model weights
    W = np.zeros((d, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float64)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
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

    # Pack weights as float32
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    W32 = W.astype(np.float32)
    b32 = b.astype(np.float32)

    # Validate sizes
    expected_floats = D_FFT * 2 + D_FFT * C + C  # mean, std, W, b
    out = struct.pack("<4i", MAGIC, D_FFT, 0, C)
    out += mean32.tobytes() + std32.tobytes() + W32.tobytes() + b32.tobytes()
    assert len(out) == 16 + 4 * expected_floats
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fft-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic 0x4646544C, int32 d=33, H=0, C=2; float32 mean[d], std[d], W[d*C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x4646544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 33 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 2 + (long)d * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float signal: (x/255)*8 - 4
        float sig[64];
        for (int j = 0; j < 64; j++) {
            sig[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Compute DFT magnitudes for k=0..32
        for (int f = 0; f < d; f++) {
            float re = 0.0f, im = 0.0f;
            float omega = 2.0f * 3.14159265358979323846f * f / 64.0f;
            for (int n = 0; n < 64; n++) {
                float angle = omega * n;
                re += sig[n] * cosf(angle);
                im -= sig[n] * sinf(angle);
            }
            feat[f] = sqrtf(re * re + im * im);
        }

        // Normalize
        for (int f = 0; f < d; f++) {
            if (std[f] > 0.0f) feat[f] = (feat[f] - mean[f]) / std[f];
            else feat[f] = 0.0f;
        }

        // Linear classification
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < d; f++) {
            score[0] += feat[f] * W[f * 2 + 0];
            score[1] += feat[f] * W[f * 2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```