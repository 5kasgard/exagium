```hypothesis
The anomaly types (spike, level shift, frequency change) are global window properties that manifest strongly in a few low-frequency DFT bins and basic statistics (mean, std, max deviation). A linear model on these 11 features (K=8 DFT magnitudes + 3 stats) captures the discriminative signal better than per-position ordinal encoding, while inference costs only ~64*K multiply-adds. If dev accuracy does not exceed label-linear by ≥0.5%, the hypothesis fails.
```
```python
"""label-dft: linear model on DFT magnitudes + statistics for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_KS = [4, 6, 8, 10, 12]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(X_uint8):
    # (x+4)/8*255 rounded and clipped to 0..255  ->  x = (byte/255)*8 - 4
    return (X_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(X_float, K):
    """X_float: (n, 64). Returns (n, K+3) features: mean, std, max_abs_dev, |fft[1..K]|."""
    n = X_float.shape[0]
    mean = X_float.mean(axis=1, keepdims=True)
    centered = X_float - mean
    std = np.sqrt((centered ** 2).mean(axis=1, keepdims=True) + 1e-8)
    max_abs_dev = np.max(np.abs(centered), axis=1, keepdims=True)
    # DFT magnitudes for bins 1..K (bin 0 is DC = mean*64, already captured by mean)
    fft = np.fft.rfft(X_float, axis=1)  # (n, 33) complex
    mags = np.abs(fft[:, 1:K + 1])      # (n, K)
    return np.concatenate([mean, std, max_abs_dev, mags], axis=1).astype(np.float32)


def train_logreg(Z, y, C, rng, epochs):
    n, d = Z.shape
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            gradW = z.T @ G + L2 * W
            gradb = G.sum(axis=0)
            t += 1
            # Adam
            mW = 0.9 * mW + 0.1 * gradW
            vW = 0.999 * vW + 0.001 * gradW * gradW
            mb = 0.9 * mb + 0.1 * gradb
            vb = 0.999 * vb + 0.001 * gradb * gradb
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X_uint8 = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_uint8.shape[0]
    assert n == 4000 and X_uint8.shape[1] == 64

    X_float = dequantize(X_uint8)
    rng = np.random.default_rng(SEED)

    # Split: last 20% for tuning
    n_val = n // 5
    idx_train = np.arange(n - n_val)
    idx_val = np.arange(n - n_val, n)

    best_K, best_acc = None, -1.0
    for K in CANDIDATE_KS:
        Feat = compute_features(X_float, K)
        # Normalize on train split
        mu = Feat[idx_train].mean(axis=0)
        sd = Feat[idx_train].std(axis=0) + 1e-8
        Z = (Feat - mu) / sd
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(idx_train)))
        W, b = train_logreg(Z[idx_train], y[idx_train], C, np.random.default_rng(SEED), epochs)
        # Validate
        Zv = Z[idx_val]
        Sv = Zv @ W + b
        pred = Sv.argmax(axis=1)
        acc = (pred == y[idx_val]).mean()
        if acc > best_acc:
            best_acc, best_K = acc, K

    # Retrain on full data with best_K
    Feat = compute_features(X_float, best_K)
    mu = Feat.mean(axis=0)
    sd = Feat.std(axis=0) + 1e-8
    Z = (Feat - mu) / sd
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, b = train_logreg(Z, y, C, np.random.default_rng(SEED), epochs)

    # Save weights: magic, d, K, C, num_features, mu, sd, b, W
    num_feat = best_K + 3
    magic = 0x4C544644  # "DFTL" little-endian
    out = struct.pack("<5i", magic, 64, best_K, C, num_feat)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dft inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C544644) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3], num_feat = hd[4];
    if (d != 64 || C != 2 || num_feat != K + 3) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20 + (long)num_feat * 4 * 2 + (long)C * 4 + (long)C * num_feat * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + num_feat;
    const float *bias = sd + num_feat;
    const float *W = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute cosine/sine for DFT bins 1..K, t=0..63
    float *cos_tbl = malloc(sizeof(float) * K * 64);
    float *sin_tbl = malloc(sizeof(float) * K * 64);
    for (int k = 1; k <= K; k++) {
        for (int t = 0; t < 64; t++) {
            double ang = 2.0 * M_PI * k * t / 64.0;
            cos_tbl[(k - 1) * 64 + t] = cos(ang);
            sin_tbl[(k - 1) * 64 + t] = sin(ang);
        }
    }

    float feat[16];  // max K=12 -> num_feat=15
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize and compute mean, centered, std, max_abs_dev
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += (xi[j] / 255.0f) * 8.0f - 4.0f;
        float mean = sum / 64.0f;
        float var = 0.0f, max_dev = 0.0f;
        float centered[64];
        for (int j = 0; j < 64; j++) {
            float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
            centered[j] = val - mean;
            float dev = centered[j] >= 0 ? centered[j] : -centered[j];
            if (dev > max_dev) max_dev = dev;
            var += centered[j] * centered[j];
        }
        float std = sqrtf(var / 64.0f + 1e-8f);

        // DFT magnitudes for bins 1..K
        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_dev;
        for (int b = 1; b <= K; b++) {
            float re = 0.0f, im = 0.0f;
            const float *ct = cos_tbl + (b - 1) * 64;
            const float *st = sin_tbl + (b - 1) * 64;
            for (int t = 0; t < 64; t++) {
                re += centered[t] * ct[t];
                im += centered[t] * st[t];
            }
            feat[2 + b] = sqrtf(re * re + im * im);
        }

        // Normalize
        for (int f = 0; f < num_feat; f++) feat[f] = (feat[f] - mu[f]) / sd[f];

        // Linear scores
        for (int c = 0; c < C; c++) {
            float s = bias[c];
            const float *wc = W + (long)c * num_feat;
            for (int f = 0; f < num_feat; f++) s += wc[f] * feat[f];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```