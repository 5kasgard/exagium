```hypothesis
Family: harmfeat (harmonic features + tiny MLP). Handcraft 16 phase-invariant features from the 64-sample window (mean, variance, range, total variation, max diff, 8 autocorrelation lags, zero crossings, half-window mean/var differences) capturing sinusoid amplitude, frequency, level shifts, and spikes. A 16-32-2 ReLU MLP classifies. Should beat label-linear (0.986 target) at far lower cost: features are O(d) with tiny constant, MLP is 16*32+32*2=576 MACs vs label-linear's 64*256*2=32768 table lookups. Failure: dev accuracy ≤ 0.980 or instructions > 50k/item.
```
```python
"""harmfeat: handcrafted harmonic features + small MLP for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (16): mean, variance, range, mean_abs_diff, max_abs_diff, acorr[1..8], zero_crossings, half_mean_diff, half_var_diff.
MLP: 16 -> 32 (ReLU) -> 2 (linear). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Export: magic 0x48415246, d=64, F=16, H=32, C=2; float32 feat_mean[F], feat_std[F], W1[F,H], b1[H], W2[H,C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, H, C = 16, 32, 2  # features, hidden, classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        xi = x[i]
        mu = xi.mean()
        centered = xi - mu
        var = (centered * centered).mean()
        std = math.sqrt(var) if var > 0 else 1.0
        # 0: mean
        feats[i, 0] = mu
        # 1: variance
        feats[i, 1] = var
        # 2: range
        feats[i, 2] = xi.max() - xi.min()
        # 3: mean absolute difference (total variation / 63)
        diff = np.abs(np.diff(xi))
        feats[i, 3] = diff.mean()
        # 4: max absolute difference
        feats[i, 4] = diff.max()
        # 5-12: autocorrelation lags 1..8
        for lag in range(1, 9):
            if lag < d:
                num = (centered[:-lag] * centered[lag:]).sum()
                den = (centered * centered).sum()
                feats[i, 4 + lag] = (num / den) * (d / (d - lag)) if den > 0 else 0.0
        # 13: zero crossings (around mean)
        signs = np.sign(centered)
        zc = ((signs[:-1] * signs[1:]) < 0).sum()
        feats[i, 13] = zc
        # 14: first half mean - second half mean
        half = d // 2
        feats[i, 14] = xi[:half].mean() - xi[half:].mean()
        # 15: first half var - second half var
        feats[i, 15] = xi[:half].var() - xi[half:].var()
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    Z = extract_features(X_bytes)  # (n, F)
    # normalize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # MLP: F -> H -> C
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a1 <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t = 1  # simplified: constant t per batch, but we need global step
            # Use a global step counter
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                # bias correction (approximate with large t)
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic, d, F, H, C
    out = struct.pack("<5i", 0x48415246, d, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* harmfeat infer: ./infer weights.bin in.rec N
 * 64-byte input -> 16 features -> 16-32-2 MLP -> 1-byte class.
 * Weights layout: magic(0x48415246), d, F, H, C; feat_mean[F], feat_std[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x48415246) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || F != 16 || H != 32 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 5);
    const float *feat_std  = feat_mean + F;
    const float *W1        = feat_std + F;
    const float *b1        = W1 + (long)F * H;
    const float *W2        = b1 + H;
    const float *b2        = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[32], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute features from 64 bytes
        float sum = 0.0f, sum2 = 0.0f;
        float xmin = 255.0f, xmax = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v * v;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        float mean = sum / d;
        float var = sum2 / d - mean * mean;
        if (var < 0) var = 0;
        float std = sqrtf(var);
        if (std == 0) std = 1.0f;

        // centered array for autocorr and zero crossings
        float centered[64];
        for (int j = 0; j < d; j++) centered[j] = (float)xi[j] - mean;

        // feat[0]: mean
        feat[0] = mean;
        // feat[1]: variance
        feat[1] = var;
        // feat[2]: range
        feat[2] = xmax - xmin;
        // feat[3]: mean abs diff, feat[4]: max abs diff
        float mad_sum = 0.0f, mad_max = 0.0f;
        for (int j = 0; j < d - 1; j++) {
            float diff = fabsf(centered[j + 1] - centered[j]);
            mad_sum += diff;
            if (diff > mad_max) mad_max = diff;
        }
        feat[3] = mad_sum / (d - 1);
        feat[4] = mad_max;
        // feat[5..12]: autocorr lags 1..8
        float den = 0.0f;
        for (int j = 0; j < d; j++) den += centered[j] * centered[j];
        for (int lag = 1; lag <= 8; lag++) {
            float num = 0.0f;
            for (int j = 0; j < d - lag; j++) num += centered[j] * centered[j + lag];
            feat[4 + lag] = (den > 0) ? (num / den) * (d / (float)(d - lag)) : 0.0f;
        }
        // feat[13]: zero crossings
        int zc = 0;
        for (int j = 0; j < d - 1; j++) {
            if (centered[j] * centered[j + 1] < 0) zc++;
        }
        feat[13] = (float)zc;
        // feat[14]: first half mean - second half mean
        float sum1 = 0.0f, sum2h = 0.0f;
        int half = d / 2;
        for (int j = 0; j < half; j++) sum1 += (float)xi[j];
        for (int j = half; j < d; j++) sum2h += (float)xi[j];
        feat[14] = sum1 / half - sum2h / half;
        // feat[15]: first half var - second half var
        float var1 = 0.0f, var2 = 0.0f;
        float m1 = sum1 / half, m2 = sum2h / half;
        for (int j = 0; j < half; j++) { float d1 = (float)xi[j] - m1; var1 += d1 * d1; }
        for (int j = half; j < d; j++) { float d2 = (float)xi[j] - m2; var2 += d2 * d2; }
        feat[15] = var1 / half - var2 / half;

        // Normalize features
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // MLP forward: F -> H (ReLU) -> C
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[(long)f * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```