```hypothesis
The anomaly types (spike, level shift, frequency change) in noisy sinusoids have distinct spectral signatures. A DFT-based model (label-dft) computes 33 real-FFT magnitudes from the 64-sample window, captures global frequency structure that per-position linear models miss, and classifies with a tiny linear/MLP head. It should beat label-linear on accuracy (spectral features are more informative for sinusoidal anomalies) at comparable cost (~2k FLOPs vs ~128 table lookups, both sub-microsecond). Failure: if dev accuracy ≤ label-linear, the spectral basis doesn't help for these specific anomalies.
```
```python
"""label-dft: DFT magnitudes + linear/MLP head for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Uses last 20% of train.in as tuning split."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [0, 16]  # linear or 1-hidden ReLU
MAGIC = 0x44465431  # 'DFT1'
NBINS = 33  # rfft of 64 real -> 33 complex bins


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(X_bytes):
    # (x+4)/8*255 rounded/clipped -> x = byte/255*8 - 4
    return (X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0)


def rfft_mags(X):
    # X: (n, 64) float32 -> (n, 33) float32 magnitudes
    return np.abs(np.fft.rfft(X, n=64)).astype(np.float32)


def zscore_fit(Z):
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def zscore_apply(Z, mu, sd):
    return (Z - mu) / sd


def train_sgd(Z, y, C, H, rng, n_epochs):
    n, d = Z.shape
    if H:
        W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W = np.zeros((d, C), np.float32)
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

    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
                g = softmax_grad(logits, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                logits = z @ W + b
                g = softmax_grad(logits, yy)
                grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def eval_acc(Z, y, C, H, params):
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W, b = params
        logits = Z @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    assert n == 4000 and card["input"]["bytes"] == 64

    # Dequantize and compute DFT magnitudes
    X_float = dequantize(X_bytes)
    Z_all = rfft_mags(X_float)  # (4000, 33)

    # Tuning split: last 20% (800) by file order
    n_tune = n // 5
    idx_train = np.arange(n - n_tune)
    idx_tune = np.arange(n - n_tune, n)
    Z_tr, y_tr = Z_all[idx_train], y[idx_train]
    Z_tu, y_tu = Z_all[idx_tune], y[idx_tune]

    # Z-score on training split only
    mu, sd = zscore_fit(Z_tr)
    Z_tr_n = zscore_apply(Z_tr, mu, sd)
    Z_tu_n = zscore_apply(Z_tu, mu, sd)

    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_tr)))

    best_H, best_acc, best_params = 0, -1.0, None
    for H in H_CHOICES:
        params = train_sgd(Z_tr_n, y_tr, C, H, rng, n_epochs)
        acc = eval_acc(Z_tu_n, y_tu, C, H, params)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    # Retrain on all data with best H
    Z_all_n = zscore_apply(Z_all, mu, sd)
    final_params = train_sgd(Z_all_n, y, C, best_H, rng, n_epochs)

    # Pack weights: magic, n_bins, H, C, mu[33], sd[33], then params
    out = struct.pack("<4i", MAGIC, NBINS, best_H, C)
    out += mu.tobytes() + sd.tobytes()
    for p in final_params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dft inference: ./infer weights.bin in.rec N
 * 64-byte windows -> dequantize -> 33-bin real FFT magnitudes -> z-score -> linear/MLP -> class byte */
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
    if (nw < 16 || hd[0] != 0x44465431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_bins = hd[1], H = hd[2], C = hd[3];
    if (n_bins != 33 || C != 2 || H < 0 || H > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 16 + 4L * (2 * n_bins + (H ? (long)n_bins * H + H + (long)H * C + C : (long)n_bins * C + C));
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + n_bins;
    const float *W1 = sd + n_bins, *b1 = W1 + (long)n_bins * (H ? H : C);
    const float *W2 = b1 + (H ? H : C), *b2 = W2 + (long)H * C;

    // Precompute cos/sin tables for 33 bins x 64 samples
    float cos_tbl[33][64], sin_tbl[33][64];
    for (int k = 0; k < 33; k++) {
        for (int n = 0; n < 64; n++) {
            double ang = 2.0 * M_PI * k * n / 64.0;
            cos_tbl[k][n] = cos(ang);
            sin_tbl[k][n] = -sin(ang);  // exp(-i*ang) = cos - i*sin
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(64 * sizeof(float));
    float *mags = malloc(n_bins * sizeof(float));
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize: x = byte * 8/255 - 4
        for (int j = 0; j < 64; j++) x_f[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // Real FFT magnitudes for 33 bins
        for (int b = 0; b < n_bins; b++) {
            float re = 0.0f, im = 0.0f;
            for (int j = 0; j < 64; j++) {
                re += x_f[j] * cos_tbl[b][j];
                im += x_f[j] * sin_tbl[b][j];
            }
            mags[b] = sqrtf(re * re + im * im);
        }

        // Z-score
        for (int b = 0; b < n_bins; b++) mags[b] = (mags[b] - mu[b]) / sd[b];

        // Forward pass
        if (H) {
            // Hidden layer: ReLU(mags @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int b = 0; b < n_bins; b++) sum += mags[b] * W1[(long)b * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // Output: hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // Linear: mags @ W1 + b1  (W1 is n_bins x C, b1 is C)
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int b = 0; b < n_bins; b++) sum += mags[b] * W1[(long)b * C + c];
                logits[c] = sum;
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```